cd "$(dirname "$0")"; gcc -w -O1 -g threads.c -lOpenCL -lpthread -o threads || exit 1
one() { for n in 1 2 3 4 5 6; do r=$(timeout 40 ./threads "$@" 2>/dev/null); e=$?; echo "exit $e $r"; done | sort | uniq -c; }
echo "== PoCL, a queue each"; one "Portable Computing Language" 1 0 4 300
echo "== Mesa, one queue for all"; one rusticl 0 0 4 300
echo "== Mesa, a queue each"; one rusticl 1 0 4 300
echo "== Mesa, one thread"; one rusticl 1 0 1 1200
echo "== Mesa, one queue, everything in one lock"; one rusticl 0 1 4 300
echo "== Mesa, a queue each, everything in one lock"; one rusticl 1 1 4 300
