"""Usage: python tests/check_mutants.py <test_module> [<test_module> ...]

Passes only if the tests pass on the real model AND fail under every mutant.
Exit code 0 = tests are strong enough; 1 = real model fails, no tests ran, or a mutant survived.
"""
import io
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import mutants  # noqa: E402


def run(modules):
    suite = unittest.TestSuite()
    for m in modules:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(m))
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    return result.wasSuccessful(), result.testsRun


def main(modules):
    ok, n = run(modules)
    print(f"real model : {'PASS' if ok else 'FAIL'} ({n} tests)")
    if n == 0 or not ok:
        print("-> the tests must run and pass on the real model first")
        return 1
    survived = 0
    for name in mutants.ALL:
        with getattr(mutants, name)():
            mutant_ok, _ = run(modules)
        if mutant_ok:
            survived += 1
        print(f"{name:34s}: {'NOT CAUGHT (test is too weak)' if mutant_ok else 'caught'}")
    print(f"result     : {'all mutants caught' if survived == 0 else f'{survived} mutant(s) survived'}")
    return 0 if survived == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python tests/check_mutants.py <test_module> ...")
    sys.exit(main(sys.argv[1:]))
