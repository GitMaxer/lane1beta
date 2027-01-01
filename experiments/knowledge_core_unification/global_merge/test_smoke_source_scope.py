"""Historical qualification never selects a changed package or hides current tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import smoke_scoped as smoke


class HistoricalSourceScope(unittest.TestCase):
    def test_exact_named_scope_no_suite_removed(self):
        self.assertEqual(smoke.HISTORICAL_NATIVE_SUITES, {
            'purple-p18-hardened', 'blue04-native-credit', 'source-margin-credit',
            'blue-hardened-credit', 'blue-phase-credit', 'purple-p27-wave4',
        })
        names = {name for name, _, _ in smoke.NATIVE}
        self.assertTrue(smoke.HISTORICAL_NATIVE_SUITES <= names)
        self.assertTrue(smoke.HISTORICAL_NATIVE_SUITES.isdisjoint(
            name for name, _, _ in smoke.PURE))
        historical = Path('/reviewed-historical')
        workspace = smoke.smoke.SHARED
        for name, directory, _ in smoke.NATIVE:
            entries = smoke.suite_shared_paths(name, historical, workspace)
            if name in smoke.HISTORICAL_NATIVE_SUITES:
                self.assertEqual(entries[0], historical)
                self.assertEqual(entries[1:], workspace)
            else:
                self.assertIs(entries, workspace)

    def test_scope_and_receipt_restored_after_original_runner_failure(self):
        historical = Path('/reviewed-historical')
        suite = tuple(s for s in smoke.NATIVE if s[0] == 'blue04-native-credit')
        workspace = smoke.smoke.SHARED
        with patch.object(smoke, 'qualify_historical_runtime', return_value=historical):
            def failed(suites):
                self.assertEqual(smoke.smoke.SHARED[0], historical)
                raise RuntimeError('injected child failure')
            with patch.object(smoke.smoke, 'run', side_effect=failed):
                with self.assertRaisesRegex(RuntimeError, 'injected child failure'):
                    smoke.run(suite, historical)
            self.assertIs(smoke.smoke.SHARED, workspace)
            with patch.object(smoke.smoke, 'run', return_value=[dict(suite=suite[0][0], tests=8, passed=True)]):
                receipt = smoke.run(suite, historical)[0]
            self.assertEqual(receipt['source_scope'], 'historical_reviewed_runtime')
            self.assertEqual(receipt['historical_native_sha256'], smoke.HISTORICAL_NATIVE_SHA)
            self.assertIs(smoke.smoke.SHARED, workspace)

    def test_missing_and_changed_packages_rejected_before_test_execution(self):
        suite = tuple(s for s in smoke.NATIVE if s[0] == 'blue04-native-credit')
        with tempfile.TemporaryDirectory() as td, patch.object(smoke.smoke.subprocess, 'run') as child:
            root = Path(td)
            package = root / 'ziwago'
            package.mkdir()
            (package / '__init__.py').write_text('# partial or changed package\n')
            for source in (None, root):
                with self.assertRaisesRegex(RuntimeError, 'exact historical native package required'):
                    smoke.run(suite, source)
            child.assert_not_called()

    def test_manifest_digest_detects_changes_and_extra_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            package = root / 'ziwago'
            package.mkdir()
            module = package / '__init__.py'
            module.write_bytes(b'')
            one = smoke.native_package_sha256(root)
            self.assertEqual(one[1], 1)
            self.assertEqual(one[0], '28acbf81c74eea10b04f97a78051bfb255b16f0cd119e2a041d947ad445dd1b0')
            module.write_bytes(b'# changed\n')
            two = smoke.native_package_sha256(root)
            self.assertEqual(two[1], 1)
            self.assertNotEqual(one, two)
            (package / 'extra.py').write_bytes(b'')
            self.assertEqual(smoke.native_package_sha256(root)[1], 2)


if __name__ == '__main__':
    unittest.main()
