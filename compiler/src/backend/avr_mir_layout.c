#include "avr_mir_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- the verification boundary ----
 *
 * Every public entry point verifies the module it is handed before it reads
 * anything else from it. Verification is linear in the module and repeated
 * per call on purpose: a module can be changed between calls, and nothing
 * here records "already verified" state that such a change would leave stale. */
int avr_mir_require_verified(const MirModule *module, const char *who) {
    char message[256];
    if (mir_verify(module, message, sizeof(message)) != 0) {
        fprintf(stderr, "avr_mir: %s: refusing invalid MIR: %s\n", who, message);
        return -1;
    }
    return 0;
}

/* ---- folding ---- */

static size_t count_uses(const MirFunction *fn, uint32_t value) {
    size_t uses = 0;
    for (size_t b = 0; b < fn->num_blocks; b++) {
        const MirBlock *block = &fn->blocks[b];
        for (size_t i = 0; i < block->count; i++) {
            uint32_t used[3];
            size_t n = mir_inst_uses(&block->insts[i], used);
            for (size_t k = 0; k < n; k++) uses += used[k] == value;
        }
        uses += mir_term_use(&block->term) == value;
    }
    return uses;
}

static int is_sram_object(const MirModule *m, MirAddress a) {
    return a.object != MIR_NONE && m->objects[a.object].kind != MIR_MEM_CONST;
}

/* The LOAD at blocks[b].insts[i], if its result is folded into the STORE at
 * i + 1. */
int avr_mir_folds_into_next(const MirModule *m, const MirFunction *fn, const MirBlock *block, size_t i) {
    const MirInst *ld = &block->insts[i];
    if (ld->op != MIR_LOAD || !is_sram_object(m, ld->addr) || i + 1 >= block->count) return 0;
    const MirInst *st = &block->insts[i + 1];
    return st->op == MIR_STORE && st->type == ld->type && is_sram_object(m, st->addr) &&
           st->a.kind == MIR_OPND_VALUE && st->a.value == ld->dst && count_uses(fn, ld->dst) == 1;
}

/* True when `value` of function `f` is a LOAD result consumed only by the
 * STORE that immediately follows it, so selection moves it through a
 * register and it needs no slot. */
int avr_mir_value_folded(const MirModule *module, uint32_t f, uint32_t value) {
    const MirFunction *fn = &module->functions[f];
    if (value < fn->num_params) return 0;
    size_t defs = 0;
    int folded = 0;
    for (size_t b = 0; b < fn->num_blocks; b++) {
        const MirBlock *block = &fn->blocks[b];
        for (size_t i = 0; i < block->count; i++) {
            if (block->insts[i].dst != value) continue;
            defs++;
            folded = avr_mir_folds_into_next(module, fn, block, i);
        }
    }
    return defs == 1 && folded;
}

/* ---- layout ---- */

size_t avr_mir_value_bytes(MirType t) {
    return t == MIR_TYPE_PTR ? AVR_MIR_PTR_BYTES : mir_int_bytes(t);
}

int avr_mir_layout_init(const MirModule *module, AvrMirLayout *layout) {
    memset(layout, 0, sizeof(*layout));
    if (avr_mir_require_verified(module, "layout") != 0) return -1;
    layout->num_objects = module->num_objects;
    layout->num_functions = module->num_functions;
    layout->object_addr = calloc(module->num_objects ? module->num_objects : 1, sizeof(uint16_t));
    layout->value_slot = calloc(module->num_functions ? module->num_functions : 1, sizeof(uint16_t *));
    layout->num_values = calloc(module->num_functions ? module->num_functions : 1, sizeof(size_t));
    layout->return_slot = calloc(module->num_functions ? module->num_functions : 1, sizeof(uint16_t));
    if (!layout->object_addr || !layout->value_slot || !layout->num_values || !layout->return_slot) {
        avr_mir_layout_free(layout);
        return -1;
    }
    for (size_t f = 0; f < module->num_functions; f++) {
        size_t n = module->functions[f].num_values;
        layout->num_values[f] = n;
        layout->value_slot[f] = calloc(n ? n : 1, sizeof(uint16_t));
        if (!layout->value_slot[f]) {
            avr_mir_layout_free(layout);
            return -1;
        }
    }
    return 0;
}

void avr_mir_layout_free(AvrMirLayout *layout) {
    for (size_t f = 0; layout->value_slot && f < layout->num_functions; f++) free(layout->value_slot[f]);
    free(layout->value_slot);
    free(layout->num_values);
    free(layout->object_addr);
    free(layout->return_slot);
    memset(layout, 0, sizeof(*layout));
}

/* The layout was made for this module as it is now: same objects, functions
 * and values. Anything added since has no address or slot. */
int avr_mir_layout_matches(const MirModule *module, const AvrMirLayout *layout) {
    int ok = layout->num_objects == module->num_objects && layout->num_functions == module->num_functions;
    for (size_t f = 0; ok && f < module->num_functions; f++) ok = layout->num_values[f] == module->functions[f].num_values;
    if (!ok) fprintf(stderr, "avr_mir: the layout was made for a different module (or before it changed)\n");
    return ok;
}

static int place(uint32_t *cursor, size_t bytes, uint16_t limit, uint16_t *out) {
    if (bytes > limit || *cursor > (uint32_t)limit - bytes) return -1;
    *out = (uint16_t)*cursor;
    *cursor += (uint32_t)bytes;
    return 0;
}

int avr_mir_layout_place_rest(const MirModule *module, AvrMirLayout *layout, uint16_t base, uint16_t limit,
                              uint16_t *end) {
    if (avr_mir_require_verified(module, "layout") != 0 || !avr_mir_layout_matches(module, layout)) return -1;
    uint32_t cursor = base;
    for (size_t i = 0; i < module->num_objects; i++) {
        if (module->objects[i].kind == MIR_MEM_CONST || layout->object_addr[i] != 0) continue;
        if (place(&cursor, module->objects[i].size, limit, &layout->object_addr[i]) != 0) {
            fprintf(stderr, "avr_mir: object '%s' does not fit in SRAM\n", module->objects[i].name);
            return -1;
        }
    }
    for (size_t f = 0; f < module->num_functions; f++) {
        const MirFunction *fn = &module->functions[f];
        for (size_t v = 0; v < fn->num_values; v++) {
            if (avr_mir_value_folded(module, (uint32_t)f, (uint32_t)v)) continue;
            if (place(&cursor, avr_mir_value_bytes(fn->value_types[v]), limit, &layout->value_slot[f][v]) != 0) {
                fprintf(stderr, "avr_mir: values of function %s do not fit in SRAM\n", fn->name);
                return -1;
            }
        }
        if (fn->return_type != MIR_TYPE_VOID &&
            place(&cursor, avr_mir_value_bytes(fn->return_type), limit, &layout->return_slot[f]) != 0) {
            fprintf(stderr, "avr_mir: return slot of function %s does not fit in SRAM\n", fn->name);
            return -1;
        }
    }
    if (end) *end = (uint16_t)cursor;
    return 0;
}

/* Every SRAM object, every value of `fn` that needs a slot, and its return
 * value have an address: an unplaced one would read and write address 0,
 * which on AVR is register r0. */
int avr_mir_layout_complete(const MirModule *module, const AvrMirLayout *layout, uint32_t fn) {
    for (size_t i = 0; i < module->num_objects; i++) {
        if (module->objects[i].kind != MIR_MEM_CONST && layout->object_addr[i] == 0) {
            fprintf(stderr, "avr_mir: selection: object '%s' has no address\n", module->objects[i].name);
            return 0;
        }
    }
    const MirFunction *f = &module->functions[fn];
    for (size_t v = 0; v < f->num_values; v++) {
        if (layout->value_slot[fn][v] == 0 && !avr_mir_value_folded(module, fn, (uint32_t)v)) {
            fprintf(stderr, "avr_mir: selection: value %zu of function %s has no slot\n", v, f->name);
            return 0;
        }
    }
    if (f->return_type != MIR_TYPE_VOID && layout->return_slot[fn] == 0) {
        fprintf(stderr, "avr_mir: selection: function %s has no return slot\n", f->name);
        return 0;
    }
    return 1;
}
