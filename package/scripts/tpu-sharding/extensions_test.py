# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build-time extensions: a module dropped beside the loader is picked up."""

import importlib
import os
import sys
import tempfile
import textwrap
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))

import oss_meshes  # noqa: E402
import oss_meshes_extensions  # noqa: E402
from serving_analysis import extensions  # noqa: E402
from serving_analysis import knobs  # noqa: E402


class ExtensionsTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _drop(self, package, name, body):
        d = os.path.join(self._tmp.name, package.__name__.replace(".", "_"))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(body))
        package.__path__.append(d)
        self.addCleanup(package.__path__.remove, d)

    def test_public_build_ships_no_extensions(self):
        self.assertEqual(extensions.collect("DETECTORS"), ())
        self.assertEqual(extensions.collect("KNOBS"), ())
        self.assertEqual(oss_meshes_extensions.collect("KERNEL_CONSTRAINTS"),
                         ())

    def test_detectors_and_knobs_are_collected(self):
        self._drop(
            extensions, "private_stack.py", """
            from serving_analysis import knobs

            def d900_private(features, ctx, session_id):
                return []

            DETECTORS = (d900_private,)
            KNOBS = (knobs.Knob(key='private.env.FLAG', framework='private',
                                kind='env', name='FLAG', default='0',
                                description='A private stack knob.',
                                source_path='private/envs.py',
                                source_token='FLAG'),)
            """)
        self.assertEqual([d.__name__ for d in extensions.collect("DETECTORS")],
                         ["d900_private"])
        self.assertEqual([k.key for k in extensions.collect("KNOBS")],
                         ["private.env.FLAG"])
        merged = importlib.reload(knobs)
        self.addCleanup(importlib.reload, knobs)
        self.assertIn("private.env.FLAG", merged.REGISTRY)

    def test_step_frameworks_teach_the_segmenter(self):
        import pandas as pd  # pylint: disable=g-import-not-at-top
        from serving_analysis import \
            segmenter  # pylint: disable=g-import-not-at-top
        self._drop(
            extensions, "toy_engine.py", '''
            class _Toy:
                name = 'toy'

                def detect(self, families, op_meta):
                    return families['family'].str.startswith('toy_').any()

                def step_families(self, families):
                    return [f for f in families['family']
                            if f.startswith('toy_')]

                def phase(self, family, bucket):
                    return 'prefill' if 'prefill' in family else None

            STEP_FRAMEWORKS = (_Toy(),)
            ''')
        fams = pd.DataFrame({
            'family': ['toy_prefill', 'toy_generate', 'other'],
            'total_ns': [3, 2, 1],
        })
        self.assertEqual(segmenter.pick_step_families(fams),
                         ('toy', ['toy_prefill', 'toy_generate']))
        self.assertEqual(
            segmenter._phase_for_variant('toy', 'toy_prefill', 64, 128),
            segmenter.PREFILL)
        # No opinion: the default bucket rule decides.
        self.assertEqual(
            segmenter._phase_for_variant('toy', 'toy_generate', 64, 128),
            segmenter.DECODE)

    def test_guardrails_drop_knob_changes(self):
        from serving_analysis import \
            context as context_lib  # pylint: disable=g-import-not-at-top
        from serving_analysis import \
            findings as F  # pylint: disable=g-import-not-at-top
        from serving_analysis import \
            guardrails  # pylint: disable=g-import-not-at-top
        self._drop(
            extensions, "toy_guard.py", """
            def no_toy(finding, ctx):
                names = {kc.name for kc in finding.knob_changes
                         if kc.name == 'TOY'}
                return names, ([f'dropped TOY from {finding.detector_id}']
                               if names else [])

            GUARDRAILS = (no_toy,)
            """)
        f = F.Finding(detector_id='Dx',
                      title='t',
                      phase='decode',
                      summary='s',
                      evidence=[],
                      knob_changes=[
                          F.KnobChange('k.TOY', 'env', 'TOY', '1'),
                          F.KnobChange('k.KEEP', 'env', 'KEEP', '1'),
                      ],
                      risk=F.Risk.PERF_ONLY,
                      confidence=F.Confidence.MEDIUM)
        out, notes = guardrails.apply([f], context_lib.ServingContext())
        self.assertEqual([kc.name for kc in out[0].knob_changes], ['KEEP'])
        self.assertIn('dropped TOY from Dx', notes)

    def test_mesh_constraints_are_collected_and_scoped(self):
        self._drop(
            oss_meshes_extensions, "private_mesh.py", """
            import oss_meshes

            def _no_tp8(m, mesh):
                return 'private stack: no TP8' if mesh.tp == 8 else None

            KERNEL_CONSTRAINTS = (oss_meshes.KernelConstraint(
                id='private_no_tp8', framework='private_stack',
                description='Private stack refuses TP8.', check=_no_tp8,
                failure_signature='TP8 refused', observed_on=(),
                source='private'),)
            """)
        merged = importlib.reload(oss_meshes)
        self.addCleanup(importlib.reload, oss_meshes)
        self.assertIn("private_no_tp8",
                      [c.id for c in merged.KERNEL_CONSTRAINTS])
        m = merged.ModelShape.from_hf_config({
            "model_type": "llama",
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "intermediate_size": 11008,
        })

        def ids(framework):
            rec = merged.evaluate_mesh(m,
                                       merged.Mesh(8, 1),
                                       hbm_gib=94.75,
                                       framework=framework,
                                       image=None)
            return [x["id"] for x in rec["rejected_by"]]

        self.assertIn("private_no_tp8", ids("private_stack"))
        self.assertNotIn("private_no_tp8", ids("vllm_torchtpu"))


if __name__ == "__main__":
    unittest.main()
