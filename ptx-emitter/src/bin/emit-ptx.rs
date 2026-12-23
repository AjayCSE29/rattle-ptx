use ptx_emitter::{compile_ir, fma_kernel_ir};

fn main() {
    match compile_ir(&fma_kernel_ir()) {
        Ok(ptx) => print!("{ptx}"),
        Err(e) => {
            eprintln!("emit error: {e}");
            std::process::exit(1);
        }
    }
}
