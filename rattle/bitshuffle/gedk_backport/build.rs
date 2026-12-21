use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RATTLE");
    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .join("../../..")
        .canonicalize()
        .expect("resolve repo root");
    let proto_dir = repo_root.join("prototypes");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    for rel in [
        "bitshuffle/src/lib.rt",
        "bitshuffle/base/src/lib.rt",
        "bitshuffle/base/specs/Lib.antt",
        "bitshuffle/base/proofs/BitshuffleTheorems.antt",
        "bitshuffle/base/proofs/Invariants.antt",
        "bitshuffle/base/proofs/Lib.antt",
        "bitshuffle/opt/src/lib.rt",
        "bitshuffle/opt/specs/Lib.antt",
        "bitshuffle/opt/proofs/Invariants.antt",
        "bitshuffle/opt/proofs/Lib.antt",
    ] {
        println!("cargo:rerun-if-changed={}", proto_dir.join(rel).display());
    }

    let status = Command::new("bazel")
        .current_dir(&proto_dir)
        .args([
            "build",
            "//bitshuffle:bitshuffle_bridge",
            "//bitshuffle/base:bitshuffle_base",
            "//bitshuffle/opt:bitshuffle_opt",
            "//bitshuffle:libbitshuffle_rattle.so",
        ])
        .status()
        .expect("invoke bazel build //bitshuffle:libbitshuffle_rattle.so");
    assert!(
        status.success(),
        "bazel build //bitshuffle:libbitshuffle_rattle.so failed"
    );

    let built_so = proto_dir.join("bazel-bin/bitshuffle/libbitshuffle_rattle.so");
    let staged_so = out_dir.join("libbitshuffle_rattle.so");
    let _ = fs::remove_file(&staged_so);
    fs::copy(&built_so, &staged_so).expect("copy libbitshuffle_rattle.so");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=bitshuffle_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
