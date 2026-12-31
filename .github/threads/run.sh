#!/bin/bash
# Temporary: compares the time with Rayon and with threads for each image. Usage: run.sh <commit with Rayon>
set -eu
root=$PWD; work=${WORK:-$(mktemp -d)}; mkdir -p "$work/bin"
for v in rayon tasks; do
    rm -rf "${work:?}/$v"; mkdir "$work/$v"
    if [ $v = rayon ]; then commit=$1; else commit=HEAD; fi
    git archive "$commit" | tar x -C "$work/$v"
    cp .github/threads/threads.rs "$work/$v/examples"
    (cd "$work/$v" && cargo build -q --release --example threads)
    cp "$work/$v/target/release/examples/threads"* "$work/bin/" 2>/dev/null || true
    mv "$work/bin/threads.exe" "$work/bin/$v" 2>/dev/null || mv "$work/bin/threads" "$work/bin/$v"
    rm -f "$work/bin/threads"*
done
rustc -O --edition 2024 -o "$work/bin/start" .github/threads/start.rs && "$work/bin/start"
cases=("1 64 64 300" "1 128 96 200" "1 160 120 100" "1 240 180 50" "1 320 240 30" "1 640 480 10" "1 1666 577 3" "4 640 480 5" "8 160 120 50")
for _ in 1 2 3; do for c in "${cases[@]}"; do for v in rayon tasks; do
    echo "$v ${c// /_} $("$work/bin/$v" $c)"
done; done; done | awk '{k=$2; if(!(k in s)){s[k]; o[++n]=k} if(!(($1,k) in m)||$3<m[$1,k])m[$1,k]=$3}
END{printf "%-18s %8s %8s\n","table","rayon","tasks";for(i=1;i<=n;i++)printf "table %-16s %8.3f %8.3f\n",o[i],m["rayon",o[i]],m["tasks",o[i]]}'
