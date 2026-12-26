cd "$(dirname "$0")"; gcc -w -fwrapv -O1 flow.c -lOpenCL -o flow || exit 1
P="Portable Computing Language"
for t in plain ilgpu; do for k in 41 44; do for l in 0 64; do
  echo "== $t $k, local $l"; echo "  PoCL: $(./flow "$P" $k $t 3 $l 2>/dev/null)"
  export MESA_SHADER_CACHE_DISABLE=true
  echo "  Mesa, 20 processes, 5 builds each:"
  seq 20 | xargs -P 4 -I{} sh -c "timeout 100 ./flow rusticl $k $t 5 $l 2>/dev/null" | sort | uniq -c | sort -rn | head -6
done; done; done
