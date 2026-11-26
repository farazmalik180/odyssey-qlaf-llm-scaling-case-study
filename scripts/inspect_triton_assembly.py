import os
import re
import sys
import subprocess
import shutil

def find_triton_cache():
    # Custom TRITON_CACHE_DIR env var first
    env_cache = os.environ.get("TRITON_CACHE_DIR")
    if env_cache and os.path.exists(env_cache):
        return env_cache
        
    # Triton cache default location is ~/.triton/cache
    home = os.path.expanduser("~")
    cache_path = os.path.join(home, ".triton", "cache")
    if os.path.exists(cache_path):
        return cache_path
        
    return None

def disassemble_cubin(filepath):
    if not shutil.which("nvdisasm"):
        return None
    try:
        # Run nvdisasm to get SASS assembly
        output = subprocess.check_output(["nvdisasm", filepath], stderr=subprocess.DEVNULL)
        return output.decode("utf-8", errors="ignore")
    except Exception as e:
        print(f"Warning: nvdisasm failed on {filepath}: {e}")
        return None

def analyze_ptx_file(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
        
    # Extract kernel name from .entry directive
    kernel_matches = re.findall(r"\.entry\s+([a-zA-Z0-9_]+)", content)
    kernel_name = kernel_matches[0] if kernel_matches else os.path.basename(filepath)
    
    # Extract register usage
    reg_matches = re.findall(r"\.reg\s+\.[a-z0-9]+\s+%\w+<(\d+)>", content)
    regs = int(reg_matches[0]) if reg_matches else 0
    
    # Check for local memory spills (st.local / ld.local)
    local_mem_decl = len(re.findall(r"\.local", content))
    ld_local = len(re.findall(r"ld\.local", content))
    st_local = len(re.findall(r"st\.local", content))
    has_spills = ld_local > 0 or st_local > 0
    
    # Check for MMA and Tensor-Core instructions in PTX
    mma_count = len(re.findall(r"mma\.sync", content))
    ldmatrix_count = len(re.findall(r"ldmatrix", content))
    wgmma_count = len(re.findall(r"wgmma", content)) # Hopper specific
    
    # Check for SASS instructions in corresponding .cubin file
    sass_hmma = 0
    sass_ldsm = 0
    sass_spills = False
    has_sass = False
    
    # Determine corresponding cubin path
    cubin_path = filepath.rsplit(".", 1)[0] + ".cubin"
    if os.path.exists(cubin_path):
        sass_content = disassemble_cubin(cubin_path)
        if sass_content:
            has_sass = True
            sass_hmma = len(re.findall(r"HMMA|IMMA|DMMA|wgmma", sass_content, re.IGNORECASE))
            sass_ldsm = len(re.findall(r"LDSM", sass_content, re.IGNORECASE))
            # SASS spills are typically STL (store local) or LDL (load local) instructions
            ldl_count = len(re.findall(r"LDL", sass_content))
            stl_count = len(re.findall(r"STL", sass_content))
            if ldl_count > 0 or stl_count > 0:
                sass_spills = True
    
    return {
        "kernel_name": kernel_name,
        "registers": regs,
        "local_mem_declarations": local_mem_decl,
        "ld_local": ld_local,
        "st_local": st_local,
        "has_spills": has_spills,
        "mma_count": mma_count,
        "ldmatrix_count": ldmatrix_count,
        "wgmma_count": wgmma_count,
        "target_sm": re.findall(r"\.target\s+sm_(\d+)", content),
        "has_sass": has_sass,
        "sass_hmma": sass_hmma,
        "sass_ldsm": sass_ldsm,
        "sass_spills": sass_spills
    }

def main():
    print("="*60)
    print("TRITON COMPILER ASSEMBLY AUDIT (PTX & SASS DISASSEMBLY)")
    print("="*60)
    
    cache_path = find_triton_cache()
    if not cache_path:
        print("Triton compile cache directory not found. Compile the kernels first.")
        sys.exit(1)
        
    print(f"Scanning Triton Cache: {cache_path}\n")
    
    ptx_files = []
    for root, dirs, files in os.walk(cache_path):
        for file in files:
            if file.endswith(".ptx"):
                ptx_files.append(os.path.join(root, file))
                
    if not ptx_files:
        print("No compiled .ptx files found in Triton cache.")
        sys.exit(0)
        
    print(f"Found {len(ptx_files)} compiled Triton assembly files:")
    print("-" * 80)
    
    markdown_report = []
    markdown_report.append("# Triton Assembly Analysis Report (PTX & SASS Audit)\n")
    markdown_report.append("| Kernel Name | Target GPU | Registers | Spills? (PTX/SASS) | PTX Tensor-Core | SASS Tensor-Core | Status |")
    markdown_report.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    
    for ptx in ptx_files:
        stats = analyze_ptx_file(ptx)
        
        # Target Architecture
        sm = f"sm_{stats['target_sm'][0]}" if stats["target_sm"] else "N/A"
        
        # Spills status
        spills = "No"
        if stats["has_spills"] or stats["sass_spills"]:
            spills_parts = []
            if stats["has_spills"]:
                spills_parts.append(f"PTX: {stats['ld_local']} ld, {stats['st_local']} st")
            if stats["sass_spills"]:
                spills_parts.append("SASS spills detected")
            spills = f"⚠️ YES ({' / '.join(spills_parts)})"
            
        # PTX Tensor core usage
        ptx_tc_instrs = []
        if stats["mma_count"] > 0:
            ptx_tc_instrs.append(f"mma.sync ({stats['mma_count']}x)")
        if stats["ldmatrix_count"] > 0:
            ptx_tc_instrs.append(f"ldmatrix ({stats['ldmatrix_count']}x)")
        if stats["wgmma_count"] > 0:
            ptx_tc_instrs.append(f"wgmma ({stats['wgmma_count']}x)")
        ptx_tc_str = ", ".join(ptx_tc_instrs) if ptx_tc_instrs else "None (Scalar)"
        
        # SASS Tensor core usage
        sass_tc_instrs = []
        if stats["has_sass"]:
            if stats["sass_hmma"] > 0:
                sass_tc_instrs.append(f"HMMA ({stats['sass_hmma']}x)")
            if stats["sass_ldsm"] > 0:
                sass_tc_instrs.append(f"LDSM ({stats['sass_ldsm']}x)")
            sass_tc_str = ", ".join(sass_tc_instrs) if sass_tc_instrs else "None (Scalar)"
        else:
            sass_tc_str = "No cubin/SASS analyzed"
            
        status = "Scalar Fallback"
        if ptx_tc_instrs or sass_tc_instrs:
            status = "✅ HMMA/WMMA lowering confirmed"
        
        print(f"Kernel: {stats['kernel_name']}")
        print(f"  Target: {sm} | Registers: {stats['registers']}")
        print(f"  Register Spills: {spills}")
        print(f"  PTX Instructions: {ptx_tc_str}")
        print(f"  SASS Instructions: {sass_tc_str}")
        print(f"  Status: {status}\n")
        
        markdown_report.append(f"| {stats['kernel_name']} | {sm} | {stats['registers']} | {spills} | {ptx_tc_str} | {sass_tc_str} | {status} |")
        
    results_dir = os.environ.get("RESULTS_DIR", "/tmp/results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "triton_assembly_report.md")
    with open(out_path, "w") as f:
        f.write("\n".join(markdown_report))
        
    print(f"Report written to {out_path}")

if __name__ == "__main__":
    main()
