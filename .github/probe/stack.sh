cd "$(dirname "$0")"; sudo apt-get install -y -q gdb > /dev/null 2>&1
export DEBUGINFOD_URLS=https://debuginfod.ubuntu.com
for own in 0 1; do
  echo "== own queue $own"
  timeout 280 gdb -batch -iex "set debuginfod enabled on" -ex "handle SIGUSR1 nostop noprint" -ex run -ex "bt 22" -ex "thread apply all bt 12" --args ./threads rusticl $own 0 4 300 2>&1 | grep -v "Downloading\|New Thread\|Thread.*exited\|^$" | cut -c1-230 | head -150
done
