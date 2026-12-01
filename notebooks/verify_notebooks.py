"""Validate notebooks; optionally execute a clean clone preview in real kernels.

python notebooks/verify_notebooks.py --execute --kernel python3
Executed outputs and the disposable clone are kept under .work, not committed.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import nbformat


ROOT = Path(__file__).resolve().parents[1]


def hashes(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts}


def clone_preview(destination):
    if (ROOT / '.git').exists():
        result = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
                                cwd=ROOT, capture_output=True, check=True)
        names = set(result.stdout.decode().split('\0')) - {''}
    else:
        names = {str(p.relative_to(ROOT)) for folder in ['python_kodlari', 'notebooks', 'model_dashboard']
                 for p in (ROOT / folder).rglob('*') if p.is_file()
                 and not {'__pycache__', 'node_modules', '.ipynb_checkpoints'}.intersection(p.parts)}
        names.update(p.name for p in ROOT.iterdir() if p.is_file())
        names.update(line[2:] for line in (ROOT / '.gitignore').read_text().splitlines()
                     if line.startswith('!/outputs/') and not line.endswith('/') and '*' not in line)
    for name in names:
        source = ROOT / name
        if source.suffix == '.zip' or not source.is_file():
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # Plain reads also work on macOS volumes where fcopyfile can stall.
        target.write_bytes(source.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--kernel', default='python3')
    args = parser.parse_args()
    notebooks = sorted((ROOT / 'notebooks').glob('*.ipynb'))
    assert len(notebooks) == 11
    count = 0
    for path in notebooks:
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == 'code':
                ast.parse(cell.source, filename=path.name)
                assert cell.execution_count is None and cell.outputs == [], 'Commit notebooks without execution outputs'
                count += 1
    result = {'notebooks': len(notebooks), 'code_cells': count, 'schema_and_syntax': 'passed'}
    if args.execute:
        from nbclient import NotebookClient
        work = ROOT / '.work'
        work.mkdir(exist_ok=True)
        session = Path(tempfile.mkdtemp(prefix='jupyter_verify_', dir=work))
        clean = session / 'project'
        clone_preview(clean)
        before = hashes(clean / 'outputs')
        executed = session / 'executed'
        executed.mkdir()

        def execute(name, replacements=None, label=None):
            book = nbformat.read(clean / 'notebooks' / name, as_version=4)
            for old, new in (replacements or {}).items():
                matches = [cell for cell in book.cells if cell.cell_type == 'code' and old in cell.source]
                assert len(matches) == 1, (name, old)
                matches[0].source = matches[0].source.replace(old, new)
            NotebookClient(book, timeout=600, kernel_name=args.kernel,
                           resources={'metadata': {'path': str(clean / 'notebooks')}}).execute()
            nbformat.write(book, executed / ((label or Path(name).stem) + '.ipynb'))
            print('PASS:', label or name, flush=True)
            return book

        for path in notebooks:
            execute(path.name)
        assert hashes(clean / 'outputs') == before, 'Preview changed source data or wrote model runs'
        blocked = execute('05_dea_ve_girdi_kontrolleri.ipynb',
                          {'DEA_CALISTIR = False': 'DEA_CALISTIR = True',
                           'GIRDI_KONTROLLERINI_CALISTIR = False': 'GIRDI_KONTROLLERINI_CALISTIR = True'},
                          'guard_no_qualified_dea')
        monthly = execute('06_yeni_ay_ve_dashboard.ipynb',
                          {'YENI_AYI_UYGULA = False': 'YENI_AYI_UYGULA = True'},
                          'guard_no_qualified_assignments')
        def streams(book):
            return '\n'.join(o.get('text', '') for c in book.cells if c.cell_type == 'code'
                             for o in c.outputs if o.output_type == 'stream')
        assert 'DEA başlatılmadı' in streams(blocked)
        assert 'Atama yapılmadı' in streams(monthly)
        assert hashes(clean / 'outputs') == before, 'Blocked stages wrote results'
        native_cases = 0
        # Also exercise the newly reachable successful branches, using a copy of
        # the verified native selection. All writes stay in the disposable clone.
        source_pointer = ROOT / 'outputs/otomatik_kumeleme/latest.json'
        if source_pointer.is_file():
            pointer = json.loads(source_pointer.read_text())
            source = Path(pointer['path'])
            decision = json.loads((source / 'decision.json').read_text())
            if decision.get('selected'):
                local = clean / 'outputs/jupyter/otomatik_kumeleme/native_verification'
                shutil.copytree(source, local)
                (local.parent / 'latest.json').write_text(json.dumps({'run_id': local.name, 'path': str(local)}))
                manifest = json.loads((source / 'manifest.json').read_text())
                execute('06_yeni_ay_ve_dashboard.ipynb',
                        {'YENI_AYI_UYGULA = False': 'YENI_AYI_UYGULA = True',
                         'selection = qualified_selection()': 'selection = qualified_selection(allow_legacy=True)',
                         'YENI_AY = "2027-01"': f'YENI_AY = "{manifest["as_of"]}"',
                         'ROOT / "veri/yeni_ay.csv"': 'ROOT / "outputs/banka_test_verisi_v4/sube_model_girdileri_aylik.csv"'},
                        'qualified_native_assignment_readback')
                import pandas as pd
                produced = list((clean / 'outputs/jupyter/aylik_atamalar').glob('*/sube_atamalari.csv'))
                assert len(produced) == 1
                actual = pd.read_csv(produced[0]).sort_values('__branch')
                expected = pd.read_csv(source / 'primary_latest.csv').sort_values('__branch')
                assert actual[['__branch', 'cluster']].to_dict('records') == expected[['__branch', 'cluster']].to_dict('records')
                assert len(actual) == manifest['source_branch_count']
                execute('05_dea_ve_girdi_kontrolleri.ipynb',
                        {'DEA_CALISTIR = False': 'DEA_CALISTIR = True',
                         'selection = qualified_selection()': 'selection = qualified_selection(allow_legacy=True)',
                         'decision = current_decision()': 'decision = current_decision(allow_legacy=True)',
                         'CCR_KIYASINI_CALISTIR = False': 'CCR_KIYASINI_CALISTIR = True',
                         'comparison_policy = read_json(ROOT / "python_kodlari/ayarlar/dea_karsilastirma.json")':
                         'comparison_policy = read_json(ROOT / "python_kodlari/ayarlar/dea_karsilastirma.json")\ncomparison_policy["perturbation_repeats"] = 2\ncomparison_policy["order_m_sizes"] = [5]'}, 'development_selection_preserves_peer_warnings_and_coverage')
                dp = json.loads((clean / 'outputs/jupyter/dea_verimlilik/latest.json').read_text())
                summary = json.loads((Path(dp['path']) / 'summary.json').read_text())
                assert summary['branches'] == summary['calculated_branches'] == manifest['source_branch_count']
                assert summary['withheld_branches'] == 0
                ep = json.loads((clean / 'outputs/jupyter/otomatik_dea/latest.json').read_text())
                efficiency_run = Path(ep['path'])
                selected_scores = pd.read_csv(efficiency_run / 'selected_scores.csv')
                assert len(selected_scores) == manifest['source_branch_count'] and selected_scores.candidate_id.nunique() == 1
                assert selected_scores.provisional.all() and not selected_scores.validated_for_real_use.any()
                efficiency_manifest = json.loads((efficiency_run / 'manifest.json').read_text())
                efficiency_decision = json.loads((efficiency_run / 'decision.json').read_text())
                assert efficiency_manifest['active'] and efficiency_manifest['development_ready']
                assert not efficiency_manifest['validated_for_real_use']
                assert efficiency_decision['status'] == 'development_selected' and efficiency_decision['selected']
                assert efficiency_decision['warnings'] and efficiency_decision['provisional']
                cases = json.loads((efficiency_run / 'case_index.json').read_text())
                assert cases and all(c['branches'] == manifest['source_branch_count'] for c in cases)
                candidates = json.loads((efficiency_run / 'candidate_scores.json').read_text())
                assert all(c['qualified'] and c['warnings'] and not c['peer_sensitivity']['required'] for c in candidates)
                import sys
                sys.path.insert(0, str(clean / 'python_kodlari'))
                from verimlilik_secimi.selection import assess, choose
                policy = json.loads((efficiency_run / 'config.json').read_text())
                policy['usage_mode'] = 'validation'
                strict = [assess(c['spec'], c['metrics'], c['cluster_metrics'], True, policy) for c in candidates]
                assert choose(strict, policy)['status'] == 'review_required'
                native_cases = 2
        execute('01_veri_ve_egitim_setleri.ipynb',
                {'EGITIM_SETINI_HAZIRLA = False': 'EGITIM_SETINI_HAZIRLA = True'},
                'training_preparation')
        pointer = json.loads((clean / 'outputs/jupyter/model_karsilastirma_v4_veri/latest.json').read_text())
        preparation = Path(pointer['path'])
        import pandas as pd
        assert {split: len(pd.read_csv(preparation / f'veri/{split}.csv')) for split in ['train', 'validation', 'test']} == {'train': 3400, 'validation': 600, 'test': 600}
        assert len(pd.read_csv(preparation / 'veri/ocak2027_tahmin_girdisi.csv')) == 200
        execute('07_coklu_veri_senaryolari.ipynb',
                {'SENARYOLARI_CALISTIR = False': 'SENARYOLARI_CALISTIR = True',
                 'SCENARIO_IDS = None': 'SCENARIO_IDS = ["invalid_duplicate"]'},
                'scenario_native_rejection_in_disposable_clone')
        pointer = json.loads((clean / 'outputs/jupyter/senaryo_testleri/latest.json').read_text())
        report = json.loads((Path(pointer['path']) / 'report.json').read_text())
        assert report['manifest']['behavior_pass_count'] == report['manifest']['case_count'] == 1
        assert report['results'][0]['pipeline_status'] == 'input_rejected'
        assert report['results'][0]['error_code'] == 'duplicate_branch_month'
        assert report['manifest']['main_runs_unchanged']
        main_budget_pointer = clean / 'outputs/banka_ust_hedefleri/latest.json'
        original_budget_pointer = main_budget_pointer.read_bytes() if main_budget_pointer.is_file() else None
        execute('08_banka_ust_hedefleri.ipynb',
                {'UST_HEDEFLERI_HESAPLA = False': 'UST_HEDEFLERI_HESAPLA = True',
                 'policy["indicators"][0]["growth_rate"] = "0.15"': 'policy["indicators"][0]["growth_rate"] = "0.20"'},
                'bank_totals_native_changed_rate_and_full_coverage')
        bp = json.loads((clean / 'outputs/jupyter/banka_ust_hedefleri/latest.json').read_text())
        br = json.loads((Path(bp['path']) / 'report.json').read_text())
        assert br['branch_count'] == 200 and len(br['budgets']) == 3
        assert br['budgets'][0]['artis_orani'] == '0.20'
        assert not br['manifest']['branch_allocation_executed']
        assert (main_budget_pointer.read_bytes() if main_budget_pointer.is_file() else None) == original_budget_pointer
        if native_cases:
            execute('09_hedef_paylastirma.ipynb',
                    {'PAYLASTIRMAYI_CALISTIR = False': 'PAYLASTIRMAYI_CALISTIR = True',
                     'TARIHSEL_TOPLAM_HESABINI_CALISTIR = False': 'TARIHSEL_TOPLAM_HESABINI_CALISTIR = True',
                     'YAKLASMA_ORANI = "0.50"': 'YAKLASMA_ORANI = "0.25"'},
                    'allocation_native_full_coverage_no_decreases')
            ap = json.loads((clean / 'outputs/jupyter/hedef_paylastirma/latest.json').read_text())
            ar = json.loads((Path(ap['path']) / 'report.json').read_text())
            assert ar['branch_count'] == 200 and len(ar['rows']) == 600
            assert ar['manifest']['closure_fraction'] == '0.25'
            assert ar['manifest']['branch_allocation_executed'] and not ar['manifest']['validated_for_real_use']
            assert ar['warnings']
            from decimal import Decimal
            assert all(Decimal(r['nihai_hedef_tl']) >= Decimal(r['mevcut_aylik_ortalama_tl']) for r in ar['rows'])
            assert all(Decimal(r['nihai_toplam_tl']) >= Decimal(r['banka_hedefi_tl']) for r in ar['summaries'])
        # Real notebook execution uses the common DataFrame API, not copied math.
        scoped_source = pd.read_csv(clean / 'outputs/hp_gst_gst2_ornek/panel.csv')
        scoped_source = scoped_source[scoped_source.gst2.eq('TL_VADESIZ')]
        scoped_source.to_csv(clean / 'outputs/scoped_notebook_fixture.csv', index=False)
        execute('10_hp_gst_gst2_kumeleme.ipynb',
                {'KIRILIMLI_KUMELEMEYI_CALISTIR = False': 'KIRILIMLI_KUMELEMEYI_CALISTIR = True',
                 'PROFIL = "full"': 'PROFIL = "technical"',
                 'ROOT / "outputs/hp_gst_gst2_ornek/panel.csv"': 'ROOT / "outputs/scoped_notebook_fixture.csv"'},
                'hp_gst_gst2_native_separate_scopes_and_report')
        sp = json.loads((clean / 'outputs/jupyter/hp_gst_gst2_kumeleme/latest.json').read_text())
        sr = json.loads((Path(sp['path']) / 'report.json').read_text())
        assert sr['manifest']['scope_count'] == 4 and sr['manifest']['source_latest_rows'] == 400
        assert {r['source_branches'] for r in sr['coverage']} == {80,120}
        assert sr['manifest']['geographic_parameter_selection']=='independent'
        assert all(sr['manifest']['checks'].values())
        assert not sr['manifest']['dea_executed'] and not sr['manifest']['target_allocation_executed']
        before_guards = hashes(clean / 'outputs')
        blocked = execute('05_dea_ve_girdi_kontrolleri.ipynb',
                          {'DEA_CALISTIR = False': 'DEA_CALISTIR = True'}, 'scope_guard_historical_dea')
        blocked_allocation = execute('09_hedef_paylastirma.ipynb',
                          {'PAYLASTIRMAYI_CALISTIR = False': 'PAYLASTIRMAYI_CALISTIR = True'}, 'scope_guard_historical_allocation')
        assert 'DEA başlatılmadı' in streams(blocked)
        assert 'Paylaştırma başlatılmadı' in streams(blocked_allocation)
        assert 'TARİHSEL' in streams(blocked) and 'TARİHSEL' in streams(blocked_allocation)
        assert hashes(clean / 'outputs') == before_guards
        result.update(real_kernel='passed', clean_clone_without_history='passed',
                      preview_did_not_write_results=True, no_qualified_model_guards='passed',
                      training_preparation='3400/600/600 + 200 forecast', executed_cases=len(notebooks) + 8 + native_cases + bool(native_cases),
                      hp_gst_gst2_separate_grids_and_historical_guards='passed',
                      allocation_full_coverage_and_no_decreases='passed' if native_cases else 'not executed: no native sources',
                      bank_totals_changed_rate_and_full_coverage='passed',
                      native_assignment_development_and_validation_policy='passed' if native_cases else 'no current native selection available',
                      verification_directory=str(session))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
