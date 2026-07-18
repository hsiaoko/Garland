"""编译 third_party/MatrixGraph。

用法：
    python scripts/build_matrixgraph.py [--cuda-host-compiler /usr/bin/g++-13]

说明：
- 会在 third_party/MatrixGraph/build 下执行 cmake 配置 + 编译。
- 默认编译的 target 包括：wcc_exec, bfs_exec, pagerank_exec,
  graph_converter 以及我们新增的 graphrag_wcc_exec, graphrag_bfs_exec,
  graphrag_pagerank_exec。
- 若系统里 g++-14 与当前 nvcc 不兼容，可通过 ``--cuda-host-compiler``
  显式指定 g++-12 / g++-13。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build MatrixGraph and GraphRAG wrapper apps."
    )
    parser.add_argument(
        "--matrixgraph-root",
        default="third_party/MatrixGraph",
        help="Path to the MatrixGraph repository.",
    )
    parser.add_argument(
        "--build-type",
        default="Release",
        choices=["Release", "Debug"],
        help="CMake build type.",
    )
    parser.add_argument(
        "--cuda-host-compiler",
        default="",
        help="CUDA host compiler, e.g. /usr/bin/g++-13.",
    )
    parser.add_argument(
        "-j",
        default=4,
        type=int,
        help="Parallel build jobs.",
    )
    args = parser.parse_args()

    root = Path(args.matrixgraph_root)
    if not root.exists():
        print(f"Error: MatrixGraph root not found: {root}", file=sys.stderr)
        sys.exit(1)

    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if args.cuda_host_compiler:
        env["CMAKE_CUDA_HOST_COMPILER"] = args.cuda_host_compiler
        env["CUDAHOSTCXX"] = args.cuda_host_compiler

    configure_cmd = [
        "cmake",
        "-S",
        str(root),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
    ]
    if args.cuda_host_compiler:
        configure_cmd.append(
            f"-DCMAKE_CUDA_HOST_COMPILER={args.cuda_host_compiler}"
        )

    # Run cmake from the project root so that relative paths in -S/-B are correct.
    project_root = root.parent.parent
    run(configure_cmd, cwd=project_root, env=env)

    targets = [
        "wcc_exec",
        "bfs_exec",
        "pagerank_exec",
        "graph_converter",
        "graphrag_wcc_exec",
        "graphrag_bfs_exec",
        "graphrag_pagerank_exec",
        "graphrag_expand_exec",
    ]
    build_cmd = [
        "cmake",
        "--build",
        str(build_dir),
        "--target",
    ] + targets + ["-j", str(args.j)]

    run(build_cmd, cwd=project_root, env=env)

    bin_dir = root / "bin"
    print("\nBuild complete. Binaries:")
    for name in targets:
        binary = bin_dir / name
        # graph_converter is placed in the tools/ subdirectory.
        if name == "graph_converter":
            binary = bin_dir / "tools" / name
        status = "OK" if binary.exists() else "MISSING"
        print(f"  {status}: {binary}")


if __name__ == "__main__":
    main()
