#include "avr_mir_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "optifine/backend/instr_buf.h"

/* ---- branch reach ----
 *
 * A block's terminator jumps at most twice: to a block (slot 0: br's target
 * or cbr's taken edge; slot 1: cbr's other edge) or to the function's exit
 * (slot 2: ret from any block but the last). Each jump is an rjmp, which
 * reaches -2048..+2047 words from the instruction after it, unless its slot
 * is marked long, when it is a jmp (two words, 3 cycles, all of flash).
 * Conditional branches never need reach: cbr's breq only hops the one jump
 * after it. Selection starts with every slot short, lays the function out in
 * flash words, marks the slots whose rjmp falls short, and selects again
 * until nothing changes. Marking only ever lengthens code, so each round
 * marks at least one new slot or ends, and a jump marked long stays long. */
#define RJMP_MIN_WORDS (-2048L)
#define RJMP_MAX_WORDS 2047L

void avr_mir_block_label(char *out, uint32_t fn, uint32_t block) {
    snprintf(out, AVR_OPERAND_LEN, ".Lf%ub%u", (unsigned)fn, (unsigned)block);
}

void avr_mir_exit_label(char *out, uint32_t fn) {
    snprintf(out, AVR_OPERAND_LEN, ".Lf%ux", (unsigned)fn);
}

/* Block id of `label` if it is one of function `fn`'s block labels. */
static int parse_block_label(const char *label, uint32_t fn, uint32_t *block) {
    char prefix[AVR_OPERAND_LEN];
    int n = snprintf(prefix, sizeof(prefix), ".Lf%ub", (unsigned)fn);
    if (strncmp(label, prefix, (size_t)n) != 0) return 0;
    const char *digits = label + n;
    if (*digits < '0' || *digits > '9') return 0;
    char *end;
    unsigned long v = strtoul(digits, &end, 10);
    if (*end != '\0' || v > UINT32_MAX) return 0;
    *block = (uint32_t)v;
    return 1;
}

/* Marks the slots of `code` (function `fn`, `num_blocks` blocks) whose rjmp
 * does not reach its label. Returns how many it newly marked, or (size_t)-1
 * when out of memory. */
size_t avr_mir_mark_long_jumps(const AvrMirCode *code, uint32_t fn, size_t num_blocks, uint8_t *long_jump) {
    long *block_word = malloc(num_blocks * sizeof(long));
    if (!block_word) return (size_t)-1;
    for (size_t b = 0; b < num_blocks; b++) block_word[b] = -1;
    long exit_word = -1, words = 0;
    char exit_name[AVR_OPERAND_LEN];
    avr_mir_exit_label(exit_name, fn);
    for (size_t g = 0; g < code->count; g++) {
        const Candidate *c = &code->segments[g].code;
        for (size_t i = 0; i < c->num_instructions; i++) {
            const AvrInstr *in = &c->instructions[i];
            uint32_t b;
            if (avr_instr_is_label(in)) {
                if (parse_block_label(in->operands[0], fn, &b) && b < num_blocks) block_word[b] = words;
                if (strcmp(in->operands[0], exit_name) == 0) exit_word = words;
            }
            words += (long)(avr_instr_flash_bytes(in) / 2);
        }
    }

    size_t marked = 0;
    uint32_t block = 0;
    unsigned ordinal = 0;
    words = 0;
    for (size_t g = 0; g < code->count; g++) {
        const Candidate *c = &code->segments[g].code;
        for (size_t i = 0; i < c->num_instructions; i++) {
            const AvrInstr *in = &c->instructions[i];
            uint32_t b;
            if (avr_instr_is_label(in) && parse_block_label(in->operands[0], fn, &b)) {
                block = b;
                ordinal = 0;
            }
            int is_rjmp = strcmp(in->mnemonic, "rjmp") == 0;
            if ((is_rjmp || strcmp(in->mnemonic, "jmp") == 0) && in->num_operands == 1) {
                long target = -1;
                size_t slot = AVR_MIR_JUMP_SLOTS;
                if (parse_block_label(in->operands[0], fn, &b) && b < num_blocks) {
                    target = block_word[b];
                    slot = ordinal++;
                } else if (strcmp(in->operands[0], exit_name) == 0) {
                    target = exit_word;
                    slot = 2;
                }
                if (slot < AVR_MIR_JUMP_SLOTS && target >= 0 && is_rjmp) {
                    long k = target - (words + 1);
                    if ((k < RJMP_MIN_WORDS || k > RJMP_MAX_WORDS) && !long_jump[block * AVR_MIR_JUMP_SLOTS + slot]) {
                        long_jump[block * AVR_MIR_JUMP_SLOTS + slot] = 1;
                        marked++;
                    }
                }
            }
            words += (long)(avr_instr_flash_bytes(in) / 2);
        }
    }
    free(block_word);
    return marked;
}
