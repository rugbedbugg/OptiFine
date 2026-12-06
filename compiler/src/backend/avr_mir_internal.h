/* Internal interface shared by the AVR MIR backend translation units
 * (avr_mir_layout.c, avr_mir_branch.c, avr_mir_select.c). */
#ifndef OPTIFINE_BACKEND_AVR_MIR_INTERNAL_H
#define OPTIFINE_BACKEND_AVR_MIR_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "optifine/backend/avr_mir.h"

/* Jump slots per block: 0 = br target / cbr taken, 1 = cbr else, 2 = ret exit. */
#define AVR_MIR_JUMP_SLOTS 3

int avr_mir_require_verified(const MirModule *module, const char *who);
size_t avr_mir_value_bytes(MirType t);
int avr_mir_layout_matches(const MirModule *module, const AvrMirLayout *layout);
int avr_mir_layout_complete(const MirModule *module, const AvrMirLayout *layout, uint32_t fn);
int avr_mir_folds_into_next(const MirModule *m, const MirFunction *fn, const MirBlock *block, size_t i);
int avr_mir_value_folded(const MirModule *module, uint32_t f, uint32_t value);

void avr_mir_block_label(char *out, uint32_t fn, uint32_t block);
void avr_mir_exit_label(char *out, uint32_t fn);
size_t avr_mir_mark_long_jumps(const AvrMirCode *code, uint32_t fn, size_t num_blocks, uint8_t *long_jump);

#endif /* OPTIFINE_BACKEND_AVR_MIR_INTERNAL_H */
