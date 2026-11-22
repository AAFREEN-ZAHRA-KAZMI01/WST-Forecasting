cd /home/claude/phase2
for H in 192 336; do ETT_H=$H python3 -I -c "import sys; sys.path.insert(0,'.'); sys.argv=['run_ext.py','ETTh2']; exec(open('run_ext.py').read())"; done
