/* The generic backend stands on its own. This test is built BACKEND_ONLY --
 * linked against optifine_backend, not optifine_core -- so it fails to link
 * if anything in the backend comes to need the workload graph or its
 * lowering, and fails to compile if a backend header comes to include a
 * workload header. It then compiles a small MIR function the way a frontend
 * would: MIR builder, verification, layout, selection, assembly text -- step
 * by step, and through the program entry point. */
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "optifine/backend/avr_instr.h"
#include "optifine/backend/avr_mir.h"
#include "optifine/backend/cost_category.h"
#include "optifine/backend/cost_model.h"
#include "optifine/backend/emit.h"
#include "optifine/backend/instr_buf.h"
#include "optifine/backend/invariant.h"
#include "optifine/backend/mir.h"

#if defined(OPTIFINE_WORKLOAD_IR_H) || defined(OPTIFINE_WORKLOAD_IR_VERIFY_H) ||                                \
    defined(OPTIFINE_WORKLOAD_CANDIDATES_H) || defined(OPTIFINE_WORKLOAD_LOWER_H) ||                            \
    defined(OPTIFINE_WORKLOAD_SRAM_LAYOUT_H) || defined(OPTIFINE_WORKLOAD_REUSE_ANALYSIS_H) ||                  \
    defined(OPTIFINE_WORKLOAD_HIR_TO_MIR_H) || defined(OPTIFINE_WORKLOAD_SELECT_H) ||                           \
    defined(OPTIFINE_WORKLOAD_PROGRAM_H) || defined(OPTIFINE_WORKLOAD_PERIODIC_H) ||                            \
    defined(OPTIFINE_WORKLOAD_DSP32_H) || defined(OPTIFINE_WORKLOAD_INGEST_H) ||                                \
    defined(OPTIFINE_WORKLOAD_DSP_BUILD_H) || defined(OPTIFINE_WORKLOAD_PB_READER_H) ||                         \
    defined(OPTIFINE_WORKLOAD_REGISTERS_H)
#error "a backend header includes a workload header"
#endif

int main(int argc, char **argv) {
    assert(argc == 2);
    CostModel cm;
    assert(cost_model_load(argv[1], &cm) == 0);

    /* u8 f(u8 a) { return a < 9 ? a + 1 : a; } */
    MirModule m;
    mir_module_init(&m);
    uint32_t f = mir_add_function(&m, "f", MIR_TYPE_I8);
    uint32_t a = mir_add_param(&m, f, MIR_TYPE_I8), c = mir_new_value(&m, f, MIR_TYPE_I8);
    uint32_t e = mir_add_block(&m, f), t = mir_add_block(&m, f), j = mir_add_block(&m, f);
    mir_emit_cmp(&m, f, e, MIR_CMP_ULT, c, MIR_TYPE_I8, mir_value(a), mir_imm(9), 0);
    mir_cbr(&m, f, e, mir_value(c), t, j);
    mir_emit_binary(&m, f, t, MIR_ADD, a, MIR_TYPE_I8, mir_value(a), mir_imm(1), 0);
    mir_br(&m, f, t, j);
    mir_ret(&m, f, j, mir_value(a));

    char msg[256];
    assert(mir_verify(&m, msg, sizeof(msg)) == 0);
    AvrMirLayout layout;
    uint16_t end;
    assert(avr_mir_layout_init(&m, &layout) == 0);
    assert(avr_mir_layout_place_rest(&m, &layout, AVR_MIR_SRAM_BASE, AVR_MIR_SRAM_LIMIT, &end) == 0);
    AvrMirCode code;
    assert(avr_mir_select_function(&m, &layout, f, 1, &cm, &code) == 0);
    FILE *out = tmpfile();
    assert(out);
    EmitUnit unit;
    emit_unit_init(&unit);
    assert(emit_program_prologue(out) == 0);
    for (size_t i = 0; i < code.count; i++) assert(emit_candidate(&unit, &code.segments[i].code, out) == 0);
    assert(emit_program_epilogue(out) == 0);
    emit_unit_free(&unit);
    rewind(out);
    char text[8192];
    size_t n = fread(text, 1, sizeof(text) - 1, out);
    text[n] = '\0';
    fclose(out);
    assert(strstr(text, "_start:") && strstr(text, ".Lf0b2:") && strstr(text, "    break"));
    avr_mir_code_free(&code);
    avr_mir_layout_free(&layout);

    /* The same through the program entry point a frontend uses. */
    AvrMirProgram program;
    assert(avr_mir_build_program(&m, f, &cm, &program) == 0);
    assert(program.num_params == 1 && program.param_bytes[0] == 1 && program.return_bytes == 1);
    assert(!program.cost.exact);
    out = tmpfile();
    assert(out);
    assert(avr_mir_emit_program(&program, out) == 0);
    rewind(out);
    n = fread(text, 1, sizeof(text) - 1, out);
    text[n] = '\0';
    fclose(out);
    assert(strstr(text, ".set optifine_param_0,") && strstr(text, ".set optifine_return,") && strstr(text, "    break"));
    avr_mir_program_free(&program);
    mir_module_free(&m);
    printf("test_backend_link: MIR -> AVR assembly through optifine_backend alone\n");
    return 0;
}
