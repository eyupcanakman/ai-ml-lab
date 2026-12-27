import subprocess
print(subprocess.run("cd /content/esp32; tail -2 setup.log; tail -2 data/prep.log 2>/dev/null; grep -E 'eval|final|DONE|Error' runs/experts65k.out 2>/dev/null | tail -3; tail -1 runs/experts65k.out 2>/dev/null; ls data/tok512 | wc -l",shell=True,capture_output=True,text=True).stdout)
