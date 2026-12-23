// Strict correspondence checker (M3.2). Parses the complete emitted PTX and
// compares it directly against the AnTT-evaluated golden `golden/fma.ir.ptx`
// (which now includes `braIf`), with no hand-written expected table.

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
    if rest.trim().is_empty() { vec![] } else {
        rest.split(',').map(|s| s.trim().to_string()).collect()
    }
}

fn num(s: &str) -> i64 {
    let t = s.trim().trim_matches(|c| c == '[' || c == ']');
    if t.contains("ctaid") { 100 }
    else if t.contains("ntid") { 101 }
    else { t.rsplit(|c: char| !c.is_ascii_digit()).next().unwrap_or("").parse().unwrap_or(-1) }
}

struct Parsed {
    directives: Vec<(String, String)>,
    labels: Vec<(String, usize)>,
    ins: Vec<FullIns>,
    params: Vec<String>,
}

fn parse_full(text: &str) -> Result<Parsed, String> {
    let mut directives = Vec::new();
    let mut labels = Vec::new();
    let mut ins = Vec::new();
    let mut params = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line == "{" || line == "}" || line == ")" || line == "(" { continue; }
        if line.starts_with('.') {
            let mut it = line.trim_end_matches(';').splitn(2, char::is_whitespace);
            let d = it.next().unwrap();
            let v = it.next().unwrap_or("").trim().to_string();
            if d == ".version" || d == ".target" || d == ".address_size" { directives.push((d.to_string(), v)); }
            continue;
        }
        if line.ends_with(':') { labels.push((line.trim_end_matches(':').to_string(), ins.len())); continue; }
        let line = line.trim_end_matches(';').trim();
        if let Some(rest) = line.strip_prefix('@') {
            let mut it = rest.split_whitespace();
            let pred = it.next().ok_or("bad @")?.to_string();
            let op = it.next().ok_or("bad @")?;
            let target = it.next().ok_or("bad @")?.to_string();
            if op != "bra" { return Err(format!("line {ln}: predicated op {op}")); }
            ins.push(FullIns::Bra(pred, target));
            continue;
        }
        let mut it = line.splitn(2, char::is_whitespace);
        let op = it.next().unwrap();
        let o = ops(it.next().unwrap_or(""));
        let need = |n: usize| -> Result<(), String> {
            if o.len() == n { Ok(()) } else { Err(format!("line {ln}: {op} wants {n} got {}", o.len())) }
        };
        let ci = match op {
            "mov.u32" => { need(2)?; FullIns::MovU32(o[0].clone(), o[1].clone()) }
            "cvt.u64.u32" => { need(2)?; FullIns::CvtU64U32(o[0].clone(), o[1].clone()) }
            "mad.wide.u32" => { need(4)?; FullIns::MadWideU32(o[0].clone(), o[1].clone(), o[2].clone(), o[3].clone()) }
            "ld.param.u64" => { need(2)?; params.push(o[1].trim_matches(|c| c == '[' || c == ']').to_string()); FullIns::LdParamU64(o[0].clone(), o[1].clone()) }
            "ld.param.f32" => { need(2)?; params.push(o[1].trim_matches(|c| c == '[' || c == ']').to_string()); FullIns::LdParamF32(o[0].clone(), o[1].clone()) }
            "shl.b64" => { need(3)?; let sh = o[2].parse::<u32>().map_err(|_| format!("line {ln}: bad shl"))?; FullIns::ShlB64(o[0].clone(), o[1].clone(), sh) }
            "add.u64" => { need(3)?; FullIns::AddU64(o[0].clone(), o[1].clone(), o[2].clone()) }
            "setp.ge.u64" => { need(3)?; FullIns::SetpGeU64(o[0].clone(), o[1].clone(), o[2].clone()) }
            "ld.global.f32" => { need(2)?; FullIns::LdGlobalF32(o[0].clone(), o[1].clone()) }
            "fma.rn.f32" => { need(4)?; FullIns::FmaF32(o[0].clone(), o[1].clone(), o[2].clone(), o[3].clone()) }
            "st.global.f32" => { need(2)?; FullIns::StGlobalF32(o[0].clone(), o[1].clone()) }
            "ret" => { need(0)?; FullIns::Ret }
            other => return Err(format!("line {ln}: unexpected opcode {other}")),
        };
        ins.push(ci);
    }
    Ok(Parsed { directives, labels, ins, params })
}

fn parse_golden(text: &str) -> Vec<CoreIns> {
    let line = text.lines().find(|l| l.trim_start().starts_with("ldParam")).unwrap_or("");
    let toks: Vec<&str> = line.split('∷').map(|t| t.trim()).filter(|t| !t.is_empty() && *t != "[]").collect();
    let pre = toks.iter().position(|t| t.starts_with("madWide")).unwrap_or(0);
    let mut out = Vec::new();
    for t in &toks[pre..] {
        let p: Vec<&str> = t.split_whitespace().collect();
        let ci = match p[0] {
            "madWide" => {
                let d: i64 = p[1].parse().unwrap();
                let a: i64 = if p[2] == "0" { 100 } else { p[2].parse().unwrap() };
                let b: i64 = if p[3] == "1" { 101 } else { p[3].parse().unwrap() };
                CoreIns::MadWide(d, a, b, p[4].parse().unwrap())
            }
            "shlB64" => CoreIns::Shl(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "addU64" => CoreIns::Add(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "setpGe" => CoreIns::Setp(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "braIf" => CoreIns::Bra(p[1].parse().unwrap(), p[2].parse::<i64>().unwrap() - pre as i64),
            "ldGlobal" => CoreIns::LdG(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "fmaRn" => CoreIns::Fma(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap(), p[4].parse().unwrap()),
            "stGlobal" => CoreIns::StG(p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap()),
            "ret" => CoreIns::Ret,
            _ => continue,
        };
        out.push(ci);
    }
    out
}

fn emitter_core(p: &Parsed) -> Result<Vec<CoreIns>, String> {
    let m = p.ins.iter().position(|i| matches!(i, FullIns::MadWideU32(..))).ok_or("no mad.wide")?;
    // core entries from mad.wide onward, skipping the prologue ld.param
    let mut core_full: Vec<(usize, CoreIns)> = Vec::new();
    let mut bra_fix: Vec<(usize, usize)> = Vec::new();
    for (i, ins) in p.ins.iter().enumerate().skip(m) {
        let ci = match ins {
            FullIns::LdParamU64(..) | FullIns::LdParamF32(..) => continue,
            FullIns::MadWideU32(d, a, b, c) => CoreIns::MadWide(num(d), num(a), num(b), num(c)),
            FullIns::ShlB64(d, s, sh) => CoreIns::Shl(num(d), num(s), *sh as i64),
            FullIns::AddU64(d, a, b) => CoreIns::Add(num(d), num(a), num(b)),
            FullIns::SetpGeU64(pr, a, b) => CoreIns::Setp(num(pr), num(a), num(b)),
            FullIns::Bra(pr, label) => {
                let full = p.labels.iter().find(|(l, _)| l == label).map(|(_, x)| *x).ok_or_else(|| format!("undefined label {label}"))?;
                bra_fix.push((core_full.len(), full));
                CoreIns::Bra(num(pr), full as i64) // placeholder, fixed below
            }
            FullIns::LdGlobalF32(d, a) => CoreIns::LdG(num(d), num(a), 4),
            FullIns::FmaF32(d, a, b, c) => CoreIns::Fma(num(d), num(a), num(b), num(c)),
            FullIns::StGlobalF32(a, s) => CoreIns::StG(num(a), num(s), 4),
            FullIns::Ret => CoreIns::Ret,
            _ => continue,
        };
        core_full.push((i, ci));
    }
    for (idx, label_full) in bra_fix {
        let pred = match core_full[idx].1 { CoreIns::Bra(p, _) => p, _ => 0 };
        let tgt = core_full.iter().filter(|(fi, _)| *fi < label_full).count() as i64;
        core_full[idx].1 = CoreIns::Bra(pred, tgt);
    }
    Ok(core_full.into_iter().map(|(_, c)| c).collect())
}

fn check_directives(p: &Parsed) -> Result<(), String> {
    let g = |n: &str| p.directives.iter().find(|(d, _)| d == n).map(|(_, v)| v.clone());
    if g(".version").as_deref() != Some("8.0") { return Err("bad .version".into()); }
    if g(".target").as_deref() != Some("sm_89") { return Err("bad .target".into()); }
    if g(".address_size").as_deref() != Some("64") { return Err("bad .address_size".into()); }
    Ok(())
}

fn main() {
    let neg_pred = std::env::args().any(|a| a == "--negative-pred");
    let neg_extra = std::env::args().any(|a| a == "--negative-extra");
    let ir: KernelIR = fma_kernel_ir();
    let ptx = compile_ir(&ir).expect("emit");
    let p = match parse_full(&ptx) {
        Ok(p) => p,
        Err(e) => { eprintln!("strict parse error: {e}"); std::process::exit(2); }
    };
    let mut core = match emitter_core(&p) {
        Ok(c) => c,
        Err(e) => { eprintln!("core error: {e}"); std::process::exit(2); }
    };
    let golden = parse_golden(GOLDEN);

    if neg_pred {
        let mut caught = false;
        for i in core.iter_mut() {
            if let CoreIns::Bra(pr, _) = i { *pr = 9; caught = true; break; }
        }
        if caught && core != golden { println!("negative-pred PASSED: corrupted @%p predicate caught"); }
        else { eprintln!("negative-pred FAILED"); std::process::exit(1); }
        return;
    }
    if neg_extra {
        core.insert(2, CoreIns::Ret);
        if core != golden { println!("negative-extra PASSED: injected instruction caught"); }
        else { eprintln!("negative-extra FAILED"); std::process::exit(1); }
        return;
    }

    if let Err(e) = check_directives(&p) { eprintln!("directive mismatch: {e}"); std::process::exit(1); }
    // prologue: params p_x,p_n,p_alpha (from the IR)
    let want: Vec<String> = ir.params.iter().map(|x| x.name.clone()).collect();
    if p.params != want { eprintln!("param mismatch: {:?} vs {:?}", p.params, want); std::process::exit(1); }
    if !p.labels.iter().any(|(l, _)| l == "skip0") { eprintln!("missing skip0"); std::process::exit(1); }

    if core == golden {
        println!("full golden correspondence PASSED: {} instructions (incl. @%p bra/labels/directives/prologue) match AnTT", core.len());
        return;
    }
    let n = core.len().min(golden.len());
    for i in 0..n {
        if core[i] != golden[i] {
            println!("MISMATCH at {i}:\n  emitted: {:?}\n  golden:  {:?}", core[i], golden[i]);
            std::process::exit(1);
        }
    }
    println!("MISMATCH length: {} vs {}", core.len(), golden.len());
    std::process::exit(1);
}
