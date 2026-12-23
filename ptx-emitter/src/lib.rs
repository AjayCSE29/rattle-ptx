//! A tiny PTX emitter mirroring `ptx-model/compiler.antt`.
//!
//! The typed kernel IR (`KExpr` / `KStmt` / `KernelIR`) matches the AnTT IR.
//! [`compile_ir`] lowers it to PTX 8.0 text for `sm_89`: it emits a fixed
//! guarded-fma prologue (64-bit `mad.wide.u32` global index) and then walks the
//! statement tree, allocating expression temporaries and emitting the memory,
//! arithmetic, guard and barrier instructions.

use std::fmt::Write;

/// Kernel expressions.
#[derive(Debug, Clone)]
pub enum KExpr {
    /// Load from the global element addressed by the prologue's `%addr`.
    LoadGlobal(usize),
    /// Load from the shared scratchpad at byte offset `idx * 4`.
    LoadShared(usize),
    Fma(Box<KExpr>, Box<KExpr>, Box<KExpr>),
    Add(Box<KExpr>, Box<KExpr>),
    Mul(Box<KExpr>, Box<KExpr>),
    Int(i64),
    /// `Var(0)` is the `alpha` kernel parameter.
    Var(usize),
}

/// Kernel statements.
#[derive(Debug, Clone)]
pub enum KStmt {
    StoreGlobal(KExpr),
    StoreShared(usize, KExpr),
    /// `gid`/`len` select the prologue `%gid` and `%n` registers.
    GuardGid {
        gid: usize,
        len: usize,
        body: Box<KStmt>,
    },
    BarSync,
    Seq(Box<KStmt>, Box<KStmt>),
    Nop,
}

/// A whole kernel.
#[derive(Debug, Clone)]
pub struct KernelIR {
    pub name: String,
    pub body: KStmt,
}

/// The benchmark's `x[i] = x[i]*alpha + alpha` kernel, expressed in the IR.
pub fn fma_kernel_ir() -> KernelIR {
    KernelIR {
        name: "fma_kernel".to_string(),
        body: KStmt::GuardGid {
            gid: 0,
            len: 0,
            body: Box::new(KStmt::StoreGlobal(KExpr::Fma(
                Box::new(KExpr::LoadGlobal(0)),
                Box::new(KExpr::Var(0)),
                Box::new(KExpr::Var(0)),
            ))),
        },
    }
}

/// Lower the IR to a complete PTX 8.0 module.
pub fn compile_ir(ir: &KernelIR) -> Result<String, String> {
    let mut out = String::new();
    out.push_str(".version 8.0\n.target sm_89\n.address_size 64\n\n");
    writeln!(out, ".visible .entry {}(", ir.name).map_err(|e| e.to_string())?;
    out.push_str("    .param .u64 p_x,\n    .param .u64 p_n,\n    .param .f32 p_alpha\n)\n{\n");
    out.push_str("    .reg .u32  %r_tid, %r_ctaid, %r_ntid;\n");
    out.push_str("    .reg .u64  %tid64, %gid, %n, %x, %off, %addr, %smem;\n");
    out.push_str("    .reg .f32  %alpha, %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7;\n");
    out.push_str("    .reg .pred %out;\n");
    out.push_str("    .shared .align 4 .f32 smem[256];\n\n");

    // Prologue: 64-bit global thread index and element address.
    out.push_str("    mov.u32      %r_tid,   %tid.x;\n");
    out.push_str("    mov.u32      %r_ctaid, %ctaid.x;\n");
    out.push_str("    mov.u32      %r_ntid,  %ntid.x;\n");
    out.push_str("    cvt.u64.u32  %tid64, %r_tid;\n");
    out.push_str("    mad.wide.u32 %gid, %r_ctaid, %r_ntid, %tid64;\n");
    out.push_str("    ld.param.u64 %n, [p_n];\n");
    out.push_str("    ld.param.u64 %x, [p_x];\n");
    out.push_str("    ld.param.f32 %alpha, [p_alpha];\n");
    out.push_str("    mov.u64      %smem, smem;\n");
    out.push_str("    mul.lo.u64   %off, %gid, 4;\n");
    out.push_str("    add.u64      %addr, %x, %off;\n\n");

    {
        let mut em = Emitter {
            out: &mut out,
            next: 0,
            label: 0,
        };
        em.stmt(&ir.body)?;
    }

    out.push_str("\n    ret;\n}\n");
    Ok(out)
}

struct Emitter<'a> {
    out: &'a mut String,
    next: usize,
    label: usize,
}

impl Emitter<'_> {
    fn fresh(&mut self) -> String {
        let r = format!("%e{}", self.next % 8);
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
            KStmt::GuardGid { body, .. } => {
                let label = format!("skip{}", self.label);
                self.label += 1;
                writeln!(self.out, "    setp.ge.u64 %out, %gid, %n;").map_err(|e| e.to_string())?;
                writeln!(self.out, "    @%out bra {label};").map_err(|e| e.to_string())?;
                self.stmt(body)?;
                writeln!(self.out, "{label}:").map_err(|e| e.to_string())?;
            }
            KStmt::StoreGlobal(e) => {
                let r = self.expr(e)?;
                writeln!(self.out, "    st.global.f32 [%addr], {r};").map_err(|e| e.to_string())?;
            }
            KStmt::StoreShared(idx, e) => {
                let r = self.expr(e)?;
                writeln!(self.out, "    st.shared.f32 [%smem+{}], {r};", idx * 4)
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
            KExpr::LoadGlobal(_) => {
                let r = self.fresh();
                writeln!(self.out, "    ld.global.f32 {r}, [%addr];").map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::LoadShared(idx) => {
                let r = self.fresh();
                writeln!(self.out, "    ld.shared.f32 {r}, [%smem+{}];", idx * 4)
                    .map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::Var(0) => Ok("%alpha".to_string()),
            KExpr::Var(i) => Err(format!("unsupported Var({i})")),
            KExpr::Int(v) => {
                let r = self.fresh();
                writeln!(self.out, "    mov.f32 {r}, 0f{:08X};", (*v as f32).to_bits())
                    .map_err(|e| e.to_string())?;
                Ok(r)
            }
            KExpr::Fma(a, b, c) => {
                let ra = self.expr(a)?;
                let rb = self.expr(b)?;
                let rc = self.expr(c)?;
                let r = self.fresh();
                writeln!(self.out, "    fma.rn.f32 {r}, {ra}, {rb}, {rc};").map_err(|e| e.to_string())?;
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
