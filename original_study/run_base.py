import sys
src = open("run_improved.py").read().replace('for var, (loss, ep, cos) in VARIANTS.items():', 'for var, (loss, ep, cos) in [("wst_base", VARIANTS["wst_base"])]:')
sys.argv = ["run_improved.py", sys.argv[1]]
exec(src)
