"""Dashboard fixtures are temporary and never write to prediction outputs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prediction_dashboard as dashboard


class DashboardTests(unittest.TestCase):
    def test_snapshot_merges_logs_without_opening_live_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix='.dashboard-test-',dir=Path(__file__).parent) as directory:
            root=Path(directory)
            for name in ('pilot_20','full_run','rag_cache'): (root/name).mkdir()
            pilot={'records':[{'submission_id':'fixture-a','request_status':'success','input_tokens':10,'output_tokens':5,'inference_time':2}], 'success_count':1,'cumulative_wall_seconds':10}
            (root/'pilot_20/checkpoint.json').write_text(json.dumps(pilot),encoding='utf-8')
            (root/'full_run/checkpoint.json').write_text('must never be read',encoding='utf-8')
            log=root/'full_run/stdout_fixture.log'
            lines=[{'reused_completed_predictions':1}, {'submission_id':'fixture-b','status':'success','input_tokens':20,'output_tokens':6,'inference_seconds':3,'timestamp_utc':'2026-11-02T06:00:10+00:00'}, {'submission_id':'fixture-c','status':'invalid_or_incomplete','inference_seconds':4,'timestamp_utc':'2026-11-02T06:00:20+00:00'}]
            log.write_text('\n'.join(json.dumps(row) for row in lines)+'\n',encoding='utf-8')
            (root/'full_run/execution.json').write_text(json.dumps({'stdout_log':str(log),'launcher_pid':1,'baseline_success':1,'started_at_utc':'2026-11-02T06:00:00+00:00'}),encoding='utf-8')
            events=[{'stage':'initial','status':'success','usage':{'prompt_tokens':30,'completion_tokens':11},'timing':{'http_attempt_count':1}}, {'stage':'initial','status':'failed_attempt','attempt':1,'usage':None}]
            (root/'rag_cache/request_events.jsonl').write_text('\n'.join(json.dumps(row) for row in events)+'\n',encoding='utf-8')
            original=dashboard.open_shared
            def guarded(path):
                self.assertNotEqual(path,root/'full_run/checkpoint.json')
                return original(path)
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'process_alive',return_value=True),patch.object(dashboard,'open_shared',side_effect=guarded):
                result=dashboard.snapshot()
            self.assertEqual(result['successful'],2)
            self.assertEqual(result['processed'],3)
            self.assertEqual(result['failed_questions'],1)
            self.assertEqual(result['input_tokens'],30)
            self.assertEqual(result['failed_requests'],1)
            self.assertEqual(result['unknown_usage_attempts'],1)
            self.assertEqual(result['refresh_seconds'],30)
            self.assertTrue(result['worker_alive'])
            for field in ('api_key','question','initial_answer','final_answer','messages','documents','records'):
                self.assertNotIn(field,result)

    def test_page_uses_thirty_second_fetch_without_page_reload(self):
        html=(Path(__file__).parent/'prediction_dashboard.html').read_text(encoding='utf-8')
        self.assertIn("fetch('/api/progress'",html)
        self.assertIn('setInterval(update,30000)',html)
        self.assertNotIn('location.reload',html)
        self.assertNotIn('http-equiv="refresh"',html)


if __name__=='__main__':
    unittest.main()
