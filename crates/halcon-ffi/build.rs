use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");

    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let output_dir = PathBuf::from(&crate_dir).join("include");

    // 确保 include 目录存在
    std::fs::create_dir_all(&output_dir).expect("无法创建 include 目录");

    let config = cbindgen::Config {
        language: cbindgen::Language::C,
        // 使用 snake_case 函数命名风格
        function: cbindgen::FunctionConfig {
            rename_args: cbindgen::RenameRule::SnakeCase,
            ..Default::default()
        },
        // 添加头文件保护宏
        header: Some(
            "/* 自动生成的 C 头文件 — 请勿手动修改 */\n/* 由 cbindgen 从 halcon-ffi/src/lib.rs 生成 */"
                .to_string(),
        ),
        include_guard: Some("HALCON_FFI_H".to_string()),
        ..Default::default()
    };

    cbindgen::Builder::new()
        .with_crate(crate_dir)
        .with_config(config)
        .generate()
        .expect("cbindgen 生成 C 头文件失败")
        .write_to_file(output_dir.join("halcon_ffi.h"));
}
