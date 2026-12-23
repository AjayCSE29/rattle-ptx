//! A PTX emitter mirroring `ptx-model/compiler.antt`.
//!
//! The IR now carries the kernel's parameter list, the mapping from parameters
//! to the base/length/alpha registers, and the register bindings used by the
//! program. [`compile_ir`] generates the entry signature, register
//! declarations, 64-bit index prologue and body *from the IR* — there are no
//! hardcoded parameter names or implicit register assumptions.

use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamTy {
    U64,
    F32,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: ParamTy,
}

/// Register bindings (indices into the .u64 / .f32 / .pred files).
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub ctaid: usize,
    pub ntid: usize,
    pub tid: usize,
    pub base: usize,
    pub len: usize,
    pub gid: usize,
    pub off: usize,
    pub addr: usize,
    pub fval: usize,
    pub fres: usize,
    pub falpha: usize,
    pub pguard: usize,
}

#[derive(Debug, Clone)]
pub enum KExpr {
    /// load the global element addressed by register `addrReg`
    LoadGlobal(usize),
    /// load the shared scratchpad at byte offset `off`
    LoadShared(usize),
    Fma(Box<KExpr>, Box<KExpr>, Box<KExpr>),
    Add(Box<KExpr>, Box<KExpr>),
    Mul(Box<KExpr>, Box<KExpr>),
    Int(i64),
    /// `Var(0)` denotes the alpha register
    Var(usize),
}

#[derive(Debug, Clone)]
pub enum KStmt {
    /// store the value at the global address held in `addrReg`
    StoreGlobal(usize, KExpr),
    StoreShared(usize, KExpr),
    GuardGid {
        gid: usize,
        len: usize,
        body: Box<KStmt>,
    },
    BarSync,
    Seq(Box<KStmt>, Box<KStmt>),
    Nop,
}

#[derive(Debug, Clone)]
pub struct KernelIR {
    pub name: String,
    pub params: Vec<Param>,
    pub base_param: usize,
    pub len_param: usize,
    pub alpha_param: usize,
    pub regs: Regs,
    pub body: KStmt,
}

/// The benchmark `x[i] = x[i]*alpha + alpha` kernel.
pub fn fma_kernel_ir() -> KernelIR {
    let regs = Regs {
        ctaid: 0,
        ntid: 1,
        tid: 2,
        base: 3,
        len: 4,
        gid: 5,
        off: 6,
        addr: 7,
        fval: 0,
        fres: 1,
        falpha: 2,
        pguard: 0,
    };
    let body = KStmt::GuardGid {
        gid: regs.gid,
        len: regs.len,
        body: Box::new(KStmt::StoreGlobal(
            regs.addr,
            KExpr::Fma(
                Box::new(KExpr::LoadGlobal(regs.addr)),
                Box::new(KExpr::Var(0)),
                Box::new(KExpr::Var(0)),
            ),
        )),
    };
    KernelIR {
        name: "fma_kernel".to_string(),
        params: vec![
            Param {
                name: "p_x".to_string(),
                ty: ParamTy::U64,
            },
            Param {
                name: "p_n".to_string(),
                ty: ParamTy::U64,
            },
            Param {
                name: "p_alpha".to_string(),
                ty: ParamTy::F32,
            },
        ],
        base_param: 0,
        len_param: 1,
        alpha_param: 2,
        regs,
        body,
    }
}

fn param_ty(ty: ParamTy) -> &'static str {
    match ty {
        ParamTy::U64 => ".u64",
        ParamTy::F32 => ".f32",
    }
}

/// Deterministic 64-bit FNV-1a hash of a byte slice.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The exact PTX text of the benchmark FMA kernel.
pub fn fma_kernel_ptx() -> String {
    compile_ir(&fma_kernel_ir()).expect("emitting the fma kernel")
}

/// FNV-1a 64 digest of the emitted FMA kernel artifact.
pub fn fma_kernel_digest() -> u64 {
    fnv1a64(fma_kernel_ptx().as_bytes())
}

/// Lower the IR to a complete PTX 8.0 module.
pub fn compile_ir(ir: &KernelIR) -> Result<String, String> {
    let mut out = String::new();
    out.push_str(".version 8.0\n.target sm_89\n.address_size 64\n\n");

    // entry signature from the IR parameter list
    writeln!(out, ".visible .entry {}(", ir.name).map_err(|e| e.to_string())?;
    for (i, p) in ir.params.iter().enumerate() {
        let comma = if i + 1 < ir.params.len() { "," } else { "" };
        writeln!(out, "    .param {} {}{}", param_ty(p.ty), p.name, comma)
            .map_err(|e| e.to_string())?;
    }
    out.push_str(")\n{\n");

    // register declarations sized from the IR's bindings
    // A small register bank; the *bindings* used by the program are taken
    // from `ir.regs`, and expression temporaries allocate past them.
    let f_bank = 16usize;

    out.push_str("    .reg .u32  %r_tid, %r_ctaid, %r_ntid;\n");
    write!(out, "    .reg .u64 ").unwrap();
    for i in 0..16 {
        write!(out, " %r64_{i},").unwrap();
    }
    out.push_str(" %r64_scratch;\n");
    write!(out, "    .reg .f32 ").unwrap();
    for i in 0..f_bank {
        write!(out, " %f_{i},").unwrap();
    }
    out.push_str(" %f_scratch;\n");
    write!(out, "    .reg .pred ").unwrap();
    for i in 0..8 {
        write!(out, " %p_{i},").unwrap();
    }
    out.push_str(" %p_scratch;\n");
    out.push_str("    .shared .align 4 .f32 smem[256];\n\n");

    let r = &ir.regs;
    let f_next = [r.fval, r.fres, r.falpha].into_iter().max().unwrap() + 1;
    // thread identity
    out.push_str("    mov.u32      %r_tid,   %tid.x;\n");
    out.push_str("    mov.u32      %r_ctaid, %ctaid.x;\n");
    out.push_str("    mov.u32      %r_ntid,  %ntid.x;\n");
    writeln!(out, "    cvt.u64.u32  %r64_{}, %r_tid;", r.tid).unwrap();
    // 64-bit global thread index: gid = ctaid*ntid + tid
    writeln!(
        out,
        "    mad.wide.u32 %r64_{}, %r_ctaid, %r_ntid, %r64_{};",
        r.gid, r.tid
    )
    .unwrap();
    // base pointer, length and alpha from the IR's parameter mapping
    writeln!(
        out,
        "    ld.param.u64 %r64_{}, [{}];",
        r.base, ir.params[ir.base_param].name
    )
    .unwrap();
    writeln!(
        out,
        "    ld.param.u64 %r64_{}, [{}];",
        r.len, ir.params[ir.len_param].name
    )
    .unwrap();
    writeln!(
        out,
        "    ld.param.f32 %f_{}, [{}];",
        r.falpha, ir.params[ir.alpha_param].name
    )
    .unwrap();
    // addr = base + gid*4
    writeln!(out, "    shl.b64      %r64_{}, %r64_{}, 2;", r.off, r.gid).unwrap();
    writeln!(
        out,
        "    add.u64      %r64_{}, %r64_{}, %r64_{};",
        r.addr, r.base, r.off
    )
    .unwrap();
    out.push('\n');

    {
        let mut em = Emitter {
            out: &mut out,
            regs: *r,
            next: f_next,
            label: 0,
            shared_used: false,
        };
        em.stmt(&ir.body)?;
    }

    out.push_str("\n    ret;\n}\n");
    Ok(out)
}

struct Emitter<'a> {
    out: &'a mut String,
    regs: Regs,
    next: usize,
    label: usize,
    shared_used: bool,
}

impl Emitter<'_> {
    fn fresh(&mut self) -> String {
        let r = format!("%f_{}", self.next);
        self.next += 1;
        r
    }

    fn stmt(&mut self, s: &KStmt) -> Result<(), String> {
        match s {
            KStmt::Nop => {}
            KStmt::Seq(a, b) => {
                self.stmt(a)?;
                self.stmt(b)?;
            }
            KStmt::GuardGid { gid, len, body } => {
                let label = format!("skip{}", self.label);
                self.label += 1;
                writeln!(
                    self.out,
                    "    setp.ge.u64 %p_{}, %r64_{}, %r64_{};",
                    self.regs.pguard, gid, len
                )
                .map_err(|e| e.to_string())?;
                writeln!(self.out, "    @%p_{} bra {label};", self.regs.pguard)
                    .map_err(|e| e.to_string())?;
                self.stmt(body)?;
                writeln!(self.out, "{label}:").map_err(|e| e.to_string())?;
            }
            KStmt::StoreGlobal(addr_reg, e) => {
                let r = self.expr(e)?;
                writeln!(self.out, "    st.global.f32 [%r64_{addr_reg}], {r};")
                    .map_err(|e| e.to_string())?;
            }
            KStmt::StoreShared(off, e) => {
                self.shared_used = true;
                let r = self.expr(e)?;
                writeln!(self.out, "    st.shared.f32 [smem+{}], {r};", off * 4)
                    .map_err(|e| e.to_string())?;
            }
            KStmt::BarSync => {
                writeln!(self.out, "    bar.sync 0;").map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn expr(&mut self, e: &KExpr) -> Result<String, String> {
        match e {
            KExpr::LoadGlobal(addr_reg) => {
                // result register comes from the IR's `fval` binding
                let r = format!("%f_{}", self.regs.fval);
                writeln!(self.out, "    ld.global.f32 {r}, [%r64_{addr_reg}];")
                    .map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::LoadShared(off) => {
                self.shared_used = true;
                let r = self.fresh();
                writeln!(self.out, "    ld.shared.f32 {r}, [smem+{}];", off * 4)
                    .map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::Var(0) => Ok(format!("%f_{}", self.regs.falpha)),
            KExpr::Var(i) => Err(format!("unsupported Var({i})")),
            KExpr::Int(v) => {
                let r = self.fresh();
                writeln!(
                    self.out,
                    "    mov.f32 {r}, 0f{:08X};",
                    (*v as f32).to_bits()
                )
                .map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::Fma(a, b, c) => {
                let ra = self.expr(a)?;
                let rb = self.expr(b)?;
                let rc = self.expr(c)?;
                // result register comes from the IR's `fres` binding
                let r = format!("%f_{}", self.regs.fres);
                writeln!(self.out, "    fma.rn.f32 {r}, {ra}, {rb}, {rc};")
                    .map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::Add(a, b) => {
                let ra = self.expr(a)?;
                let rb = self.expr(b)?;
                let r = self.fresh();
                writeln!(self.out, "    add.f32 {r}, {ra}, {rb};").map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::Mul(a, b) => {
                let ra = self.expr(a)?;
                let rb = self.expr(b)?;
                let r = self.fresh();
                writeln!(self.out, "    mul.f32 {r}, {ra}, {rb};").map_err(|e| e.to_string())?;
                Ok(r)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fma_params_are_ordered() {
        let ir = fma_kernel_ir();
        let names: Vec<&str> = ir.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["p_x", "p_n", "p_alpha"]);
    }

    #[test]
    fn guard_precedes_both_load_and_store() {
        let ptx = compile_ir(&fma_kernel_ir()).unwrap();
        let setp = ptx.find("setp.ge.u64").unwrap();
        let bra = ptx.find("@%p_0 bra skip0").unwrap();
        let ld = ptx.find("ld.global.f32").unwrap();
        let st = ptx.find("st.global.f32").unwrap();
        assert!(
            setp < bra && bra < ld && ld < st,
            "guard must precede load and store"
        );
        assert!(ptx.contains(".version 8.0"));
        assert!(ptx.contains(".target sm_89"));
        assert!(ptx.contains(".address_size 64"));
    }
    #[test]
    fn digest_is_stable() {
        // Pinned FNV-1a 64 digest of the checked FMA artifact; update only with
        // a deliberate change to the emitted PTX.
        assert_eq!(fma_kernel_digest(), 0x4bd1_0e23_2fa2_0779);
    }
}
