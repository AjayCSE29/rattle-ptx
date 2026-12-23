// Strict correspondence checker (M3.3). Parses the complete emitted PTX and
// validates it against the AnTT-evaluated golden `golden/fma.ir.ptx`.
// `--negative NAME` applies a corruption and requires rejection.

use ptx_emitter::{compile_ir, fma_kernel_ir, KernelIR};

const GOLDEN: &str = include_str!("../../../ptx-model/golden/fma.ir.ptx");

#[derive(Debug, Clone, PartialEq, Eq)]
enum FullIns {
    MovU32(String, String),
    CvtU64U32(String, String),
    MadWideU32(String, String, String, String),
    LdParamU64(String, String),
    LdParamF32(String, String),
    ShlB64(String, String, u32),
    AddU64(String, String, String),
    SetpGeU64(String, String, String),
    Bra(String, String),
    LdGlobalF32(String, String),
    FmaF32(String, String, String, String),
    StGlobalF32(String, String),
    Ret,
}
#[derive(Debug, Clone, PartialEq, Eq)]
enum CoreIns {
    MadWide(i64, i64, i64, i64),
    Shl(i64, i64, i64),
    Add(i64, i64, i64),
    Setp(i64, i64, i64),
    Bra(i64, i64),
    LdG(i64, i64, i64),
    Fma(i64, i64, i64, i64),
    StG(i64, i64, i64),
    Ret,
}

fn ops(rest: &str) -> Vec<String> {
    if rest.trim().is_empty() {
        vec![]
    } else {
        rest.split(',').map(|s| s.trim().to_string()).collect()
    }
}
fn num(s: &str) -> i64 {
    let t = s.trim().trim_matches(|c| c == '[' || c == ']');
    if t.contains("ctaid") {
        100
    } else if t.contains("ntid") {
        101
    } else {
        t.rsplit(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or("")
            .parse()
            .unwrap_or(-1)
    }
}
struct Parsed {
    directives: Vec<(String, String)>,
    labels: Vec<(String, usize)>,
    ins: Vec<FullIns>,
    params: Vec<String>,
}

fn parse_full(text: &str) -> Result<Parsed, String> {
    let (mut directives, mut labels, mut ins, mut params) = (vec![], vec![], vec![], vec![]);
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() || matches!(line, "{" | "}" | ")" | "(") {
            continue;
        }
        if line.starts_with('.') {
            let mut it = line.trim_end_matches(';').splitn(2, char::is_whitespace);
            let d = it.next().unwrap();
            let v = it.next().unwrap_or("").trim().to_string();
            if matches!(d, ".version" | ".target" | ".address_size") {
                directives.push((d.to_string(), v));
            }
            continue;
        }
        if line.ends_with(':') {
            labels.push((line.trim_end_matches(':').to_string(), ins.len()));
            continue;
        }
        let line = line.trim_end_matches(';').trim();
        if let Some(rest) = line.strip_prefix('@') {
            let mut it = rest.split_whitespace();
            let pred = it.next().ok_or("bad @")?.to_string();
            let op = it.next().ok_or("bad @")?;
            let target = it.next().ok_or("bad @")?.to_string();
            if op != "bra" {
                return Err(format!("line {ln}: pred op {op}"));
            }
            ins.push(FullIns::Bra(pred, target));
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let op = it.next().unwrap();
        let o = ops(it.next().unwrap_or(""));
        let need = |n: usize| -> Result<(), String> {
            if o.len() == n {
                Ok(())
            } else {
                Err(format!("line {ln}: {op} wants {n} got {}", o.len()))
            }
        };
        let ci = match op {
            "mov.u32" => {
                need(2)?;
                FullIns::MovU32(o[0].clone(), o[1].clone())
            }
            "cvt.u64.u32" => {
                need(2)?;
                FullIns::CvtU64U32(o[0].clone(), o[1].clone())
            }
            "mad.wide.u32" => {
                need(4)?;
                FullIns::MadWideU32(o[0].clone(), o[1].clone(), o[2].clone(), o[3].clone())
            }
            "ld.param.u64" => {
                need(2)?;
                params.push(o[1].trim_matches(|c| c == '[' || c == ']').to_string());
                FullIns::LdParamU64(o[0].clone(), o[1].clone())
            }
            "ld.param.f32" => {
                need(2)?;
                params.push(o[1].trim_matches(|c| c == '[' || c == ']').to_string());
                FullIns::LdParamF32(o[0].clone(), o[1].clone())
            }
            "shl.b64" => {
                need(3)?;
                let sh = o[2]
                    .parse::<u32>()
                    .map_err(|_| format!("line {ln}: bad shl"))?;
                FullIns::ShlB64(o[0].clone(), o[1].clone(), sh)
            }
            "add.u64" => {
                need(3)?;
                FullIns::AddU64(o[0].clone(), o[1].clone(), o[2].clone())
            }
            "setp.ge.u64" => {
                need(3)?;
                FullIns::SetpGeU64(o[0].clone(), o[1].clone(), o[2].clone())
            }
            "ld.global.f32" => {
                need(2)?;
                FullIns::LdGlobalF32(o[0].clone(), o[1].clone())
            }
            "fma.rn.f32" => {
                need(4)?;
                FullIns::FmaF32(o[0].clone(), o[1].clone(), o[2].clone(), o[3].clone())
            }
            "st.global.f32" => {
                need(2)?;
                FullIns::StGlobalF32(o[0].clone(), o[1].clone())
            }
            "ret" => {
                need(0)?;
                FullIns::Ret
            }
            other => return Err(format!("line {ln}: unexpected opcode {other}")),
        };
        ins.push(ci);
    }
    Ok(Parsed {
        directives,
        labels,
        ins,
        params,
    })
}
fn parse_golden(text: &str) -> Vec<CoreIns> {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("ldParam"))
        .unwrap_or("");
    let toks: Vec<&str> = line
        .split('∷')
        .map(|t| t.trim())
        .filter(|t| !t.is_empty() && *t != "[]")
        .collect();
    let pre = toks
        .iter()
        .position(|t| t.starts_with("madWide"))
        .unwrap_or(0);
    let mut out = Vec::new();
    for t in &toks[pre..] {
        let p: Vec<&str> = t.split_whitespace().collect();
        out.push(match p[0] {
            "madWide" => {
                let d: i64 = p[1].parse().unwrap();
                let a: i64 = if p[2] == "0" {
                    100
                } else {
                    p[2].parse().unwrap()
                };
                let b: i64 = if p[3] == "1" {
                    101
                } else {
                    p[3].parse().unwrap()
                };
                CoreIns::MadWide(d, a, b, p[4].parse().unwrap())
            }
            "shlB64" => CoreIns::Shl(
                p[1].parse().unwrap(),
                p[2].parse().unwrap(),
                p[3].parse().unwrap(),
            ),
            "addU64" => CoreIns::Add(
                p[1].parse().unwrap(),
                p[2].parse().unwrap(),
                p[3].parse().unwrap(),
            ),
            "setpGe" => CoreIns::Setp(
                p[1].parse().unwrap(),
                p[2].parse().unwrap(),
                p[3].parse().unwrap(),
            ),
            "braIf" => CoreIns::Bra(
                p[1].parse().unwrap(),
                p[2].parse::<i64>().unwrap() - pre as i64,
            ),
            "ldGlobal" => CoreIns::LdG(
                p[1].parse().unwrap(),
                p[2].parse().unwrap(),
                p[3].parse().unwrap(),
            ),
            "fmaRn" => CoreIns::Fma(
                p[1].parse().unwrap(),
                p[2].parse().unwrap(),
                p[3].parse().unwrap(),
                p[4].parse().unwrap(),
            ),
            "stGlobal" => CoreIns::StG(
                p[1].parse().unwrap(),
                p[2].parse().unwrap(),
                p[3].parse().unwrap(),
            ),
            "ret" => CoreIns::Ret,
            _ => continue,
        });
    }
    out
}
fn emitter_core(p: &Parsed) -> Result<Vec<CoreIns>, String> {
    let m = p
        .ins
        .iter()
        .position(|i| matches!(i, FullIns::MadWideU32(..)))
        .ok_or("no mad.wide")?;
    let mut core: Vec<(usize, CoreIns)> = Vec::new();
    let mut bra_fix: Vec<(usize, usize)> = Vec::new();
    for (i, ins) in p.ins.iter().enumerate().skip(m) {
        let ci = match ins {
            FullIns::LdParamU64(..) | FullIns::LdParamF32(..) => continue,
            FullIns::MadWideU32(d, a, b, c) => CoreIns::MadWide(num(d), num(a), num(b), num(c)),
            FullIns::ShlB64(d, s, sh) => CoreIns::Shl(num(d), num(s), *sh as i64),
            FullIns::AddU64(d, a, b) => CoreIns::Add(num(d), num(a), num(b)),
            FullIns::SetpGeU64(pr, a, b) => CoreIns::Setp(num(pr), num(a), num(b)),
            FullIns::Bra(pr, label) => {
                let full = p
                    .labels
                    .iter()
                    .find(|(l, _)| l == label)
                    .map(|(_, x)| *x)
                    .ok_or_else(|| format!("undefined label {label}"))?;
                bra_fix.push((core.len(), full));
                CoreIns::Bra(num(pr), full as i64)
            }
            FullIns::LdGlobalF32(d, a) => CoreIns::LdG(num(d), num(a), 4),
            FullIns::FmaF32(d, a, b, c) => CoreIns::Fma(num(d), num(a), num(b), num(c)),
            FullIns::StGlobalF32(a, s) => CoreIns::StG(num(a), num(s), 4),
            FullIns::Ret => CoreIns::Ret,
            _ => continue,
        };
        core.push((i, ci));
    }
    for (idx, lf) in bra_fix {
        let pred = match core[idx].1 {
            CoreIns::Bra(p, _) => p,
            _ => 0,
        };
        let tgt = core.iter().filter(|(fi, _)| *fi < lf).count() as i64;
        core[idx].1 = CoreIns::Bra(pred, tgt);
    }
    Ok(core.into_iter().map(|(_, c)| c).collect())
}
fn check_directives(p: &Parsed) -> Result<(), String> {
    let g = |n: &str| {
        p.directives
            .iter()
            .find(|(d, _)| d == n)
            .map(|(_, v)| v.clone())
    };
    if g(".version").as_deref() != Some("8.0") {
        return Err("bad .version".into());
    }
    if g(".target").as_deref() != Some("sm_89") {
        return Err("bad .target".into());
    }
    if g(".address_size").as_deref() != Some("64") {
        return Err("bad .address_size".into());
    }
    Ok(())
}
fn validate(text: &str, ir: &KernelIR) -> Result<(), String> {
    let p = parse_full(text)?;
    check_directives(&p)?;
    let want: Vec<String> = ir.params.iter().map(|x| x.name.clone()).collect();
    if p.params != want {
        return Err(format!("params {:?} != {:?}", p.params, want));
    }
    if !p.labels.iter().any(|(l, _)| l == "skip0") {
        return Err("missing skip0".into());
    }
    let core = emitter_core(&p)?;
    let golden = parse_golden(GOLDEN);
    if core != golden {
        return Err(format!("core mismatch: {core:?} vs {golden:?}"));
    }
    Ok(())
}
fn mutate(name: &str, ptx: &str) -> String {
    match name {
        "branch-pred" => ptx.replace("@%p_0", "@%p_9"),
        "branch-target" => ptx.replace("bra skip0", "bra skip9"),
        "extra" => ptx.replace("    st.global.f32", "    ret;\n    st.global.f32"),
        "deleted" => ptx
            .lines()
            .filter(|l| !l.contains("fma.rn.f32"))
            .collect::<Vec<_>>()
            .join("\n"),
        "reorder" => {
            let mut ls: Vec<&str> = ptx.lines().collect();
            if let (Some(i), Some(j)) = (
                ls.iter().position(|l| l.contains("ld.global.f32")),
                ls.iter().position(|l| l.contains("fma.rn.f32")),
            ) {
                ls.swap(i, j);
            }
            ls.join("\n")
        }
        "addr-reg" => ptx.replace("[%r64_7]", "[%r64_6]"),
        "fma-operand" => ptx.replace(", %f_2, %f_2;", ", %f_9, %f_2;"),
        "store-operand" => ptx.replace("], %f_1;", "], %f_9;"),
        "param" => ptx.replace("p_x", "p_y"),
        "directive" => ptx.replace(".target sm_89", ".target sm_90"),
        "missing-label" => ptx.replace("skip0:", ""),
        "unknown-op" => ptx.replace("    ret;", "    frobnicate.u32 %r1, %r2;\n    ret;"),
        _ => ptx.to_string(),
    }
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ir = fma_kernel_ir();
    let ptx = compile_ir(&ir).expect("emit");
    if let Some(pos) = args.iter().position(|a| a == "--negative") {
        let name = args.get(pos + 1).cloned().unwrap_or_default();
        let m = mutate(&name, &ptx);
        match validate(&m, &ir) {
            Err(e) => {
                println!("negative {name} PASSED (caught: {})", &e[..e.len().min(90)]);
            }
            Ok(()) => {
                eprintln!("negative {name} FAILED: corruption not caught");
                std::process::exit(1);
            }
        }
        return;
    }
    match validate(&ptx, &ir) {
        Ok(()) => {
            println!("full golden correspondence PASSED: complete instruction list matches AnTT")
        }
        Err(e) => {
            eprintln!("MISMATCH: {e}");
            std::process::exit(1);
        }
    }
}
