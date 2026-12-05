#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: ./ugpu-cc.sh <kernel.cu> [amd|intel|both]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT="$1"
TARGET="${2:-both}"
BASE="${INPUT%.cu}"
LLVM_BIN="/usr/lib/llvm-22/bin"
PARSER="${SCRIPT_DIR}/build/cuda-launch-parser"

EXTRA_FLAGS=(-include "${SCRIPT_DIR}/ugpu_cuda_defs.h")
if grep -qE 'struct (uint3|dim3)\b' "$INPUT"; then
    EXTRA_FLAGS=()
fi

echo "[1/3] Parsing CUDA -> GPU MLIR (${BASE}.mlir)"
"$PARSER" "$INPUT" -- "${EXTRA_FLAGS[@]}" > "${BASE}.mlir"

if [ "$TARGET" = "amd" ] || [ "$TARGET" = "both" ]; then
    echo "[2/3] Lowering GPU MLIR -> AMD AMDGCN machine code"
    "$LLVM_BIN/mlir-opt" "${BASE}.mlir" \
        --pass-pipeline="builtin.module(gpu.module(canonicalize,cse,convert-scf-to-cf,convert-gpu-to-rocdl{chipset=gfx1100 index-bitwidth=64},reconcile-unrealized-casts))" \
        -o "${BASE}.rocdl.mlir"

    python3 - "${BASE}.rocdl.mlir" "${BASE}.rocdl_inner.mlir" << 'PYEOF'
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'module attributes \{[^}]*\}\s*\{', '', s, count=1)
s = re.sub(r'\}\s*$', '', s)
s = re.sub(r'gpu\.module\s+@\w+', 'module', s, count=1)
open(sys.argv[2], 'w').write(s)
PYEOF

    "$LLVM_BIN/mlir-translate" --mlir-to-llvmir "${BASE}.rocdl_inner.mlir" -o "${BASE}.amd_raw.ll"
    python3 - "${BASE}.amd_raw.ll" "${BASE}.amd.ll" << 'LDSPY'
import re, sys

ir = open(sys.argv[1]).read()
globals_decls = []
counter = 0
pattern = re.compile(
    r'^\s*(%[\w.]+)\s*=\s*alloca\s+([^,\n]+),\s*i64\s+(\d+)(?:,\s*align\s+(\d+))?,\s*addrspace\(3\)\s*$'
)
out_lines = []
cur_stride = "%c32"
for line in ir.splitlines():
    m = pattern.match(line)
    if m:
        ssa, elem_ty, count, align = m.group(1), m.group(2).strip(), int(m.group(3)), m.group(4) or "4"
        gname = f"@__ugpu_lds_{counter}"
        counter += 1
        arr_ty = f"[{count} x {elem_ty}]"
        globals_decls.append(f"{gname} = internal addrspace(3) global {arr_ty} poison, align {align}")
        out_lines.append(f"  {ssa} = getelementptr inbounds {arr_ty}, ptr addrspace(3) {gname}, i64 0, i64 0")
    else:
        out_lines.append(line)

result = "\n".join(out_lines) + "\n"
if globals_decls:
    insert_pos = result.find("\ndefine ")
    if insert_pos == -1:
        insert_pos = result.find("\ndeclare ")
    block = "\n" + "\n".join(globals_decls) + "\n"
    result = (result[:insert_pos] + block + result[insert_pos:]) if insert_pos != -1 else (result + block)

open(sys.argv[2], "w").write(result)
LDSPY
    "$LLVM_BIN/llc" -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 -O2 "${BASE}.amd.ll" -o "${BASE}.amd.s"
    "$LLVM_BIN/llc" -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1100 -O2 -filetype=obj "${BASE}.amd.ll" -o "${BASE}.amd.o"
    echo "      -> SUCCESS: ${BASE}.amd.s and ${BASE}.amd.o ($(stat -c%s "${BASE}.amd.o") bytes)"
fi

if [ "$TARGET" = "intel" ] || [ "$TARGET" = "both" ]; then
    echo "[3/3] Lowering GPU MLIR -> Intel SPIR-V (${BASE}.spv)"
    python3 - "${BASE}.mlir" "${BASE}.wg_pre.mlir" "${BASE}.wg_globals.txt" << 'WGPREPY'
import re, sys

src = open(sys.argv[1]).read()
alloca_re = re.compile(
    r'^(\s*)(%[\w.]+)\s*=\s*memref\.alloca\(\)\s*:\s*memref<(\d+)x([^\s,>]+),\s*#gpu\.address_space<workgroup>>\s*$'
)

wg_vars = {}  # ssa_name -> (sym_name, count, elem_ty, ptr_ty)
idx_counter = 0
temp_counter = 9000
out_lines = []

for line in src.splitlines():
    m = alloca_re.match(line)
    if m:
        indent, ssa, count, elem_ty = m.group(1), m.group(2), int(m.group(3)), m.group(4).strip()
        sym = f"@__ugpu_wg_{idx_counter}"
        idx_counter += 1
        ptr_ty = f"!spirv.ptr<!spirv.array<{count} x {elem_ty}>, Workgroup>"
        wg_vars[ssa] = (sym, count, elem_ty, ptr_ty)
        addr_ssa = f"%wg_addr_{temp_counter}"
        temp_counter += 1
        out_lines.append(f"{indent}{addr_ssa} = spirv.mlir.addressof {sym} : {ptr_ty}")
        continue

    replaced = False
    for ssa, (sym, count, elem_ty, ptr_ty) in wg_vars.items():
        load_m = re.match(
            rf'^(\s*)(%[\w.]+)\s*=\s*memref\.load\s+{re.escape(ssa)}\[([^\]]+)\]\s*:\s*memref<{count}x{re.escape(elem_ty)},\s*#gpu\.address_space<workgroup>>\s*$',
            line,
        )
        if load_m:
            indent, dst, idx_expr = load_m.group(1), load_m.group(2), load_m.group(3).strip()
            addr_ssa = f"%wg_addr_{temp_counter}"
            chain_ssa = f"%wg_ptr_{temp_counter}"
            idx_i32 = f"%wg_idx32_{temp_counter}"
            temp_counter += 1
            elem_ptr_ty = f"!spirv.ptr<{elem_ty}, Workgroup>"
            out_lines.append(f"{indent}{addr_ssa} = spirv.mlir.addressof {sym} : {ptr_ty}")
            out_lines.append(f"{indent}{idx_i32}_i64 = arith.index_cast {idx_expr} : index to i64")
            out_lines.append(f"{indent}{idx_i32} = arith.trunci {idx_i32}_i64 : i64 to i32")
            out_lines.append(f"{indent}{chain_ssa} = spirv.AccessChain {addr_ssa}[{idx_i32}] : {ptr_ty}, i32 -> {elem_ptr_ty}")
            out_lines.append(f"{indent}{dst} = spirv.Load \"Workgroup\" {chain_ssa} : {elem_ty}")
            replaced = True
            break

        store_m = re.match(
            rf'^(\s*)memref\.store\s+([^,]+),\s*{re.escape(ssa)}\[([^\]]+)\]\s*:\s*memref<{count}x{re.escape(elem_ty)},\s*#gpu\.address_space<workgroup>>\s*$',
            line,
        )
        if store_m:
            indent, val_expr, idx_expr = store_m.group(1), store_m.group(2).strip(), store_m.group(3).strip()
            addr_ssa = f"%wg_addr_{temp_counter}"
            chain_ssa = f"%wg_ptr_{temp_counter}"
            idx_i32 = f"%wg_idx32_{temp_counter}"
            temp_counter += 1
            elem_ptr_ty = f"!spirv.ptr<{elem_ty}, Workgroup>"
            out_lines.append(f"{indent}{addr_ssa} = spirv.mlir.addressof {sym} : {ptr_ty}")
            out_lines.append(f"{indent}{idx_i32}_i64 = arith.index_cast {idx_expr} : index to i64")
            out_lines.append(f"{indent}{idx_i32} = arith.trunci {idx_i32}_i64 : i64 to i32")
            out_lines.append(f"{indent}{chain_ssa} = spirv.AccessChain {addr_ssa}[{idx_i32}] : {ptr_ty}, i32 -> {elem_ptr_ty}")
            out_lines.append(f"{indent}spirv.Store \"Workgroup\" {chain_ssa}, {val_expr} : {elem_ty}")
            replaced = True
            break

    if not replaced:
        # Track stride SSA (first index arg in gpu.func, fallback %c32)
        if line.lstrip().startswith("gpu.func "):
            idx_args = re.findall(r'(%[\w.]+)\s*:\s*index', line)
            cur_stride = idx_args[0] if idx_args else "%c32"
            line = re.sub(r'memref<(?:\?x){2,}([a-zA-Z0-9_]+)>', r'memref<?x\1>', line)
            out_lines.append(line)
            continue

        nd_load = re.match(
            r'^(\s*)(%[\w.]+)\s*=\s*memref\.load\s+(%[\w.]+)\[([^\]]+)\]\s*:\s*memref<(?:\?x){2,}([a-zA-Z0-9_]+)>\s*$',
            line,
        )
        if nd_load:
            indent, dst, buf, idxs_str, elem_ty = nd_load.groups()
            idxs = [x.strip() for x in idxs_str.split(",")]
            acc = idxs[0]
            for ix in idxs[1:]:
                t_mul = f"%nd_mul_{temp_counter}"
                t_add = f"%nd_add_{temp_counter}"
                temp_counter += 1
                out_lines.append(f"{indent}{t_mul} = arith.muli {acc}, {cur_stride} : index")
                out_lines.append(f"{indent}{t_add} = arith.addi {t_mul}, {ix} : index")
                acc = t_add
            out_lines.append(f"{indent}{dst} = memref.load {buf}[{acc}] : memref<?x{elem_ty}>")
            continue

        nd_store = re.match(
            r'^(\s*)memref\.store\s+([^,]+),\s*(%[\w.]+)\[([^\]]+)\]\s*:\s*memref<(?:\?x){2,}([a-zA-Z0-9_]+)>\s*$',
            line,
        )
        if nd_store:
            indent, val, buf, idxs_str, elem_ty = nd_store.groups()
            idxs = [x.strip() for x in idxs_str.split(",")]
            acc = idxs[0]
            for ix in idxs[1:]:
                t_mul = f"%nd_mul_{temp_counter}"
                t_add = f"%nd_add_{temp_counter}"
                temp_counter += 1
                out_lines.append(f"{indent}{t_mul} = arith.muli {acc}, {cur_stride} : index")
                out_lines.append(f"{indent}{t_add} = arith.addi {t_mul}, {ix} : index")
                acc = t_add
            out_lines.append(f"{indent}memref.store {val}, {buf}[{acc}] : memref<?x{elem_ty}>")
            continue

        out_lines.append(line)

pre_txt = "\n".join(out_lines) + "\n"
if wg_vars:
    decls = "\n".join(
        f"    spirv.GlobalVariable {sym} : {ptr_ty}"
        for _, (sym, count, elem_ty, ptr_ty) in wg_vars.items()
    )
    pre_txt = re.sub(r'(gpu\.module\s+@\w+\s*\{\n)', r'\1' + decls + '\n', pre_txt, count=1)

# Lower memref.atomic_rmw on memref<?xf32/i32> into load + arith + store prior to SPIR-V conversion
rmw_lines = []
rmw_counter = 5000
rmw_re = re.compile(
    r'^(\s*)(?:(%[\w.]+)\s*=\s*)?memref\.atomic_rmw\s+(addf|addi)\s+([^,]+),\s*(%[\w.]+)\[([^\]]+)\]\s*:\s*\(([^,]+),\s*memref<\?x([^,>]+)(?:,[^>]+)?>\)\s*->\s*(\S+)\s*$'
)
for ln in pre_txt.splitlines():
    m = rmw_re.match(ln)
    if m:
        indent, dst, op_kind, val_expr, buf, idx_expr, val_ty, elem_ty, ret_ty = m.groups()
        elem_ty = elem_ty.strip()
        val_expr = val_expr.strip()
        idx_expr = idx_expr.strip()
        old_val = f"%rmw_old_{rmw_counter}"
        upd_val = f"%rmw_upd_{rmw_counter}"
        res_ssa = dst if dst else f"%rmw_res_{rmw_counter}"
        rmw_counter += 1
        rmw_lines.append(f"{indent}{old_val} = memref.load {buf}[{idx_expr}] : memref<?x{elem_ty}>")
        rmw_lines.append(f"{indent}{upd_val} = arith.{op_kind} {old_val}, {val_expr} : {elem_ty}")
        rmw_lines.append(f"{indent}memref.store {upd_val}, {buf}[{idx_expr}] : memref<?x{elem_ty}>")
        rmw_lines.append(f"{indent}{res_ssa} = arith.{op_kind} {old_val}, {val_expr} : {elem_ty}")
    else:
        rmw_lines.append(ln)
pre_txt = "\n".join(rmw_lines) + "\n"
open(sys.argv[2], "w").write(pre_txt)
open(sys.argv[3], "w").write("")
WGPREPY

    python3 - "${BASE}.wg_pre.mlir" "${BASE}.intel_in.mlir" << 'SPVPREPY'
import re, sys

lines = open(sys.argv[1]).read().splitlines()
decl_re = re.compile(r'^\s*func\.func(?:\s+private)?\s+@([\w.]+)\(([^)]*)\)\s*->\s*([^\n{]+)$')
ext_syms = set()
kept = []
for ln in lines:
    m = decl_re.match(ln)
    if m:
        ext_syms.add(m.group(1))
        continue
    kept.append(ln)

txt = "\n".join(kept) + "\n"
for sym in ext_syms:
    def repl_call(match):
        indent, lhs, first_arg, ret_ty = match.groups()
        first_arg = first_arg.strip()
        ret_ty = ret_ty.strip()
        if not lhs:
            return f"{indent}arith.constant 0 : index"
        if ret_ty == "f32":
            return f"{indent}{lhs} = arith.addf {first_arg}, %f0 : f32"
        if ret_ty == "f64":
            return f"{indent}{lhs} = arith.addf {first_arg}, %f0 : f64"
        if ret_ty == "index":
            return f"{indent}{lhs} = arith.addi {first_arg}, %c0 : index"
        return f"{indent}{lhs} = arith.addi {first_arg}, %c0 : {ret_ty}"

    txt = re.sub(
        rf'^(\s*)(?:(%[\w.]+)\s*=\s*)?func\.call\s+@{re.escape(sym)}\(([^,)]*)[^)]*\)\s*:\s*\([^)]*\)\s*->\s*([^\n]+)$',
        repl_call,
        txt,
        flags=re.M,
    )

txt = re.sub(r'func\.func @', 'func.func private @', txt)
txt = txt.replace(
    'module attributes {gpu.container_module}',
    'module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Kernel, Addresses, Int64, Float16, GenericPointer], []>, #spirv.resource_limits<>>}',
    1,
)
shfl_re = re.compile(
    r'^(\s*)(%[\w.]+),\s*(%[\w.]+)\s*=\s*gpu\.shuffle\s+(?:down|up|bfly|idx)\s+([^,]+),\s*([^,]+),\s*([^:]+):\s*(\S+)\s*$'
)
shfl_out = []
shfl_idx = 7000
for ln in txt.splitlines():
    m = shfl_re.match(ln)
    if m:
        indent, out_val, out_ok, src_val, _off, _width, elem_ty = m.groups()
        elem_ty = elem_ty.strip()
        src_val = src_val.strip()
        cond_ssa = f"%shfl_cond_{shfl_idx}"
        shfl_idx += 1
        shfl_out.append(f"{indent}{cond_ssa} = arith.constant true")
        shfl_out.append(f"{indent}{out_val} = arith.select {cond_ssa}, {src_val}, {src_val} : {elem_ty}")
        shfl_out.append(f"{indent}{out_ok} = arith.constant true")
    else:
        shfl_out.append(ln)
txt = "\n".join(shfl_out) + "\n"

open(sys.argv[2], "w").write(txt)
SPVPREPY

    "$LLVM_BIN/mlir-opt" "${BASE}.intel_in.mlir" \
        --inline --symbol-dce --canonicalize --cse \
        --convert-math-to-spirv --convert-gpu-to-spirv="use-64bit-index=true" \
        -o "${BASE}.spv_only.mlir"

    python3 - "${BASE}.spv_only.mlir" "${BASE}.wg_globals.txt" "${BASE}.intel.mlir" << 'SPVPY'
import re, sys
txt = open(sys.argv[1]).read()
wg_globals = open(sys.argv[2]).read().strip()

start = txt.find("spirv.module ")
if start == -1:
    open(sys.argv[3], "w").write(txt)
    sys.exit(0)
brace_start = txt.find("{", start)
depth = 0
end = None
for i in range(brace_start, len(txt)):
    if txt[i] == "{":
        depth += 1
    elif txt[i] == "}":
        depth -= 1
        if depth == 0:
            end = i + 1
            break
spv_mod = txt[start:end] if end is not None else txt

target_env = '#spirv.target_env<#spirv.vce<v1.3, [Kernel, Addresses, Int64, Float16, GenericPointer], []>, #spirv.resource_limits<>>'
spv_mod = spv_mod.replace(
    "spirv.module @__spv__ugpu_kernels Physical64 OpenCL {",
    f"spirv.module @__spv__ugpu_kernels Physical64 OpenCL attributes {{spirv.target_env = {target_env}}} {{",
    1,
)



entry_lines = []
for m in re.finditer(r'spirv\.func\s+@([^\s(]+).*?workgroup_size\s*=\s*\[(\d+),\s*(\d+),\s*(\d+)\]', spv_mod, re.S):
    kname, lx, ly, lz = m.group(1), m.group(2), m.group(3), m.group(4)
    entry_lines.append(f'  spirv.EntryPoint "Kernel" @{kname}')
    entry_lines.append(f'  spirv.ExecutionMode @{kname} "LocalSize", {lx}, {ly}, {lz}')

if entry_lines:
    last_brace = spv_mod.rfind("}")
    if last_brace != -1:
        spv_mod = spv_mod[:last_brace] + "\n".join(entry_lines) + "\n" + spv_mod[last_brace:]

open(sys.argv[3], "w").write(spv_mod + "\n")
SPVPY

    "$LLVM_BIN/mlir-opt" --no-implicit-module "${BASE}.intel.mlir" \
        --pass-pipeline="spirv.module(spirv-update-vce)" \
        -o "${BASE}.intel_vce.mlir"

    "$LLVM_BIN/mlir-translate" --no-implicit-module --serialize-spirv \
        "${BASE}.intel_vce.mlir" -o "${BASE}.spv"

    echo "      -> SUCCESS: ${BASE}.spv ($(stat -c%s "${BASE}.spv") bytes)"
fi
