"""Exercise the real pilot orchestration with inert training and GPU commands."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PilotLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="miniple-pilot-check-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for directory in ("scripts", "docs", "bin", "data/ultrafineweb_pilot"):
            (self.root / directory).mkdir(parents=True)
        shutil.copy2(ROOT / "scripts/emily_training_runs.sh", self.root / "scripts")
        data = self.root / "data/ultrafineweb_pilot"
        (data / "metadata.json").write_text("{}\n")
        digest = hashlib.sha256((data / "metadata.json").read_bytes()).hexdigest()
        (self.root / "docs/pilot_data.sha256").write_text(f"{digest}  metadata.json\n")
        self.log = self.root / "calls.jsonl"
        self.env = dict(os.environ, PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"],
                        CALL_LOG=str(self.log), PYTHON=str(self.root / "bin/python"),
                        PYTHONDONTWRITEBYTECODE="1")
        for key in ("PILOT_DIRTY", "PILOT_LOCKED", "PILOT_INVALID", "PILOT_FAIL"):
            self.env.pop(key, None)
        self.command("git", """
import os, sys
if sys.argv[1] == 'status':
    print(' M train.py' if os.environ.get('PILOT_DIRTY') else '', end='')
else:
    print('fixture-commit')
""")
        self.command("flock", "import os, sys\nsys.exit(1 if os.environ.get('PILOT_LOCKED') else 0)\n")
        self.command("date", "import sys\nprint('1' if sys.argv[1] == '+%s' else '2026-12-05T12:00:00+00:00')\n")
        self.command("sha256sum", """
import hashlib, sys
from pathlib import Path
if sys.argv[1] == '--check':
    for row in Path(sys.argv[2]).read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            sys.exit(1)
else:
    path = Path(sys.argv[1])
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
""")
        self.command("nvidia-smi", """
import json, os
with open(os.environ['CALL_LOG'], 'a') as log:
    log.write(json.dumps({'event': 'gpu'}) + '\\n')
print('RTX 3090, GPU-FIXTURE, fixture-driver')
""")
        self.command("python", f"""
import json, os, sys
if sys.argv[1] == '-':
    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
elif sys.argv[1:4] == ['-m', 'pip', 'freeze']:
    print('fixture==1')
else:
    assert '--validate-data-only' in sys.argv
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    with open(os.environ['CALL_LOG'], 'a') as log:
        log.write(json.dumps({{'event': 'validate'}}) + '\\n')
    sys.exit(7 if os.environ.get('PILOT_INVALID') else 0)
""")
        # Training is replaced only in the isolated fixture, never in the repository.
        train = self.root / "scripts/train.sh"
        train.write_text(f"#!/usr/bin/env bash\nexec {sys.executable!r} scripts/fake_train.py \"$@\"\n")
        (self.root / "scripts/fake_train.py").write_text("""
import json, os, sys
from pathlib import Path
out = Path(os.environ['OUT_DIR'])
out.mkdir(parents=True, exist_ok=True)
record = {'event': 'train', 'out': str(out), 'args': sys.argv[1:],
          'exponent': os.environ['COOLDOWN_EXPONENT'],
          'seed': os.environ['SEED'], 'stage1': os.environ['STAGE1_TOKENS'],
          'decay': os.environ['DECAY_TOKENS']}
with open(os.environ['CALL_LOG'], 'a') as log:
    log.write(json.dumps(record) + '\\n')
(out / 'metrics.jsonl').write_text(json.dumps(
    {'event': 'validation', 'step': 1830, 'loss': 4.0}) + '\\n')
if os.environ.get('PILOT_FAIL'):
    (out / 'status').write_text('failed (exit 9)\\n')
    sys.exit(9)
(out / 'status').write_text('complete\\n')
(out / 'stage1_end.pt').write_bytes(b'fixture-checkpoint')
(out / 'final_l3_mix.pt').write_bytes(b'fixture-final')
""")

    def command(self, name, source):
        path = self.root / "bin" / name
        path.write_text(f"#!{sys.executable}\n" + source)
        path.chmod(0o755)

    def run_pilot(self, **overrides):
        return subprocess.run(["bash", "scripts/emily_training_runs.sh"], cwd=self.root,
                              env=dict(self.env, **overrides), capture_output=True, text=True)

    def calls(self):
        return [json.loads(row) for row in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_control_and_branches_share_checkpoint_and_finished_runs_are_skipped(self):
        result = self.run_pilot()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([row['event'] for row in calls[:2]], ['validate', 'gpu'])
        training = [row for row in calls if row['event'] == 'train']
        self.assertEqual([row['exponent'] for row in training], ['1.0', '1.0', '0.5', '0.7'])
        self.assertEqual(training[0]['args'], [])
        for row in training[1:]:
            self.assertEqual(row['args'], ['--resume', 'runs/pilot_linear/stage1_end.pt'])
        for row in training:
            self.assertEqual((row['seed'], row['stage1'], row['decay']),
                             ('1337', '210000000', '90000000'))
        self.assertTrue((self.root / 'runs/environment.txt').is_file())
        self.assertEqual(self.run_pilot().returncode, 0)
        self.assertEqual(len([r for r in self.calls() if r['event'] == 'train']), 4)

    def test_changed_data_stops_before_gpu_or_training(self):
        (self.root / 'data/ultrafineweb_pilot/metadata.json').write_text('changed')
        self.assertNotEqual(self.run_pilot().returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_failed_data_validation_stops_before_gpu_or_training(self):
        result = self.run_pilot(PILOT_INVALID='1')
        self.assertEqual(result.returncode, 7)
        self.assertEqual(self.calls(), [{'event': 'validate'}])

    def test_dirty_checkout_or_locked_runner_stops_before_gpu_or_training(self):
        for override in ('PILOT_DIRTY', 'PILOT_LOCKED'):
            with self.subTest(override=override):
                self.assertNotEqual(self.run_pilot(**{override: '1'}).returncode, 0)
                self.assertEqual(self.calls(), [])

    def test_failed_control_is_preserved_and_not_restarted_automatically(self):
        result = self.run_pilot(PILOT_FAIL='1')
        self.assertEqual(result.returncode, 9)
        log = self.root / 'runs/pilot_linear/metrics.jsonl'
        original = log.read_bytes()
        self.assertNotEqual(self.run_pilot().returncode, 0)
        self.assertEqual(log.read_bytes(), original)
        self.assertEqual(len([r for r in self.calls() if r['event'] == 'train']), 1)


if __name__ == '__main__':
    unittest.main()
