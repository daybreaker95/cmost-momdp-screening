"""The numbers printed in the paper against the result files in results/dp.

Values are typed in as printed (Tables 2, 3, 4, 5A, S22, S28 and the abstract);
each must equal the stored result after rounding. No simulation is run.

python tests/test_paper_numbers.py
python -m pytest tests/test_paper_numbers.py
"""
from __future__ import annotations

import json
import os

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'dp'))
HEAD, Q10, Q5 = 'dp_death_lam0.001561_q10y', 'q10y', 'q5y'
BEST10, BEST5 = 'bestfixed_q10y_54_64_74', 'bestfixed_q5y_48_54_60_66_72_78'


def load(name):
    with open(os.path.join(RES, name + '.json'), encoding='utf-8') as f:
        return json.load(f)


def same(value, printed, digits, what):
    # half a unit of the last printed digit, plus float noise for exact ties
    assert abs(value - printed) <= 0.5 * 10 ** -digits + 1e-9, f'{what}: stored {value}, printed {printed}'


def test_table_2():
    # colonoscopies per person, CRC deaths (SE), CRC diagnoses (SE), complication deaths, per 100,000
    rows = {
        'none': (0.000, 1887.0, 15.0, 4556.3, 20.8, 0.6),
        Q10: (2.574, 1027.6, 8.5, 2693.9, 15.4, 8.1),
        BEST10: (2.443, 981.3, 9.7, 2616.6, 18.2, 7.4),
        HEAD: (2.288, 899.4, 10.0, 2511.0, 15.0, 8.3),
        'q10y_surv': (2.946, 880.8, 9.7, 2371.7, 16.8, 10.1),
        'dp_death_lam0.001189_surv': (2.875, 817.2, 8.4, 2300.0, 10.0, 10.0),
        'us_q10y_surv': (3.578, 819.7, 10.3, 2269.3, 18.7, 14.5),
        Q5: (4.984, 789.6, 9.8, 2233.9, 12.4, 15.9),
        BEST5: (4.880, 721.6, 7.6, 2131.8, 15.5, 15.1),
        'dp_death_lam0.00069_q5y': (4.581, 681.4, 7.4, 2048.1, 15.0, 17.4),
    }
    t = load('paired_tables')['table2']
    keys = ('colos_per_person', 'crc_death_per_100k', 'crc_death_se', 'incidence_per_100k', 'incidence_se',
            'comp_death_per_100k')
    for arm, printed in rows.items():
        assert t[arm]['n'] == 1_000_000
        for k, v, d in zip(keys, printed, (3, 1, 1, 1, 1, 1)):
            same(t[arm][k], v, d, f'Table 2, {arm}, {k}')


def test_table_3():
    # adaptive minus comparator: colonoscopies, deaths, SE, diagnoses, SE
    rows = {
        f'{HEAD} - {Q10}': (-0.287, -128.2, 13.4, -182.9, 14.6),
        f'{HEAD} - {BEST10}': (-0.155, -81.9, 14.1, -105.6, 16.7),
        f'dp_death_lam0.00069_q5y - {Q5}': (-0.403, -108.2, 11.9, -185.8, 20.2),
        f'dp_death_lam0.00069_q5y - {BEST5}': (-0.298, -40.2, 9.2, -83.7, 16.0),
        'dp_death_lam0.001189_surv - q10y_surv': (-0.072, -63.6, 11.3, -71.7, 11.8),
        'dp_death_lam0.001189_surv - us_q10y_surv': (-0.703, -2.5, 12.4, 30.7, 19.6),
        'dp_death_lam0.00107_us - us_q10y_surv': (-0.298, -53.6, 12.4, -32.6, 21.5),
        'dp_death_lam0.00101_us - us_q10y_surv': (0.077, -71.0, 12.4, -79.4, 25.7),
        f'dp_death_lam0.001561_obsclass - {Q10}': (-0.911, -184.9, 9.6, -381.3, 17.1),
    }
    t = load('paired_tables')['table3']

    def stat(cell):                                            # (mean, chunk SE)
        if isinstance(cell, dict):
            return cell['mean'], cell.get('se_chunk', cell.get('se'))
        return cell[0], cell[1]
    for pair, (c, d, dse, x, xse) in rows.items():
        same(stat(t[pair]['colos'])[0], c, 3, f'Table 3, {pair}, colonoscopies')
        for k, v, se in (('death', d, dse), ('dx', x, xse)):
            m, s = stat(t[pair][k])
            same(m, v, 1, f'Table 3, {pair}, {k}'); same(s, se, 1, f'Table 3, {pair}, {k} SE')


def test_table_s28_common_age_rule():
    e = load('eval_age75_us_n1000000')
    a = e['aggregate']
    for arm, colos, death in (('us_q10y_surv', 3.578, 819.7), ('us_q10y_surv_to75', 3.497, 880.4),
                              ('dp_s75c600_death_lam0.001', 3.694, 763.0), ('dp_s75c600_death_lam0.00101', 3.336, 799.4),
                              ('dp_a75c600_death_lam0.001', 3.599, 822.2), ('dp_a75c600_death_lam0.00108', 2.801, 896.4)):
        same(a[arm]['colos']['mean'], colos, 3, f'S28, {arm}, colonoscopies')
        same(a[arm]['death']['mean'], death, 1, f'S28, {arm}, deaths')
    mixed = {c.split(' - ')[1]: v for c, v in e['contrasts'].items() if c.startswith('mix[')}
    for ref, d, se in (('us_q10y_surv', -44.9, 12.2), ('us_q10y_surv_to75', -48.7, 13.1)):
        same(mixed[ref]['death']['mean'], d, 1, f'S28, mixture - {ref}')
        same(mixed[ref]['death']['se'], se, 1, f'S28, mixture - {ref}, SE')


def test_table_5a_perturbed_engines():
    rows = {'onset125': (2153, 1117, 1090, 971), 'prog125': (2245, 1190, 1129, 1019), 'det085': (1890, 1136, 1088, 987),
            'rp0.75': (1956, 1010, 977, 943), 'rp0.5': (1981, 1033, 976, 951)}
    t = load('eval_perturbed_n1000000')['engines']
    for eng, printed in rows.items():
        for arm, v in zip(('none', Q10, BEST10, HEAD), printed):
            same(t[eng]['arms'][arm]['crc_death_per_100k'], v, 0, f'Table 5A, {eng}, {arm}')


def test_table_4_learners():
    # colonoscopies per person, CRC deaths, extra colonoscopies (%) for the MOMDP's mortality; replicate 0
    rows = {('Fitted-Q', 'deaths + 0.415 dx', 0.0065): (1.438, 1130.3, 12),
            ('Fitted-Q', 'deaths + 0.415 dx', 0.003): (2.847, 867.0, 13),
            ('Fitted-Q', 'deaths only', 0.00205): (2.613, 909.9, 18),
            ('Fitted-Q', 'deaths only', 0.001561): (3.475, 819.9, 22),
            ('Fitted-Q', 'deaths only', 0.001189): (3.628, 794.0, 19),
            ('Neural fitted-Q', 'deaths only', 0.00205): (1.920, 1135.5, 51),
            ('Neural fitted-Q', 'deaths only', 0.001561): (2.696, 982.0, 50),
            ('Neural fitted-Q', 'deaths only', 0.001189): (4.627, 821.0, 62)}
    c = load('learner_comparison')
    assert c['population_check']['population_identical'] is True
    got = {(p['method'], p['objective'], p['lam']): p for p in c['policies'] if p['replicate'] == 0}
    for key, (colos, deaths, pct) in rows.items():
        same(got[key]['colos'], colos, 3, f'Table 4, {key}, colonoscopies')
        same(got[key]['deaths'], deaths, 1, f'Table 4, {key}, deaths')
        same(got[key]['extra_colos_pct'], pct, 0, f'Table 4, {key}, extra colonoscopies')
    s = c['summary']                                           # ranges over three replicates (abstract, S22)
    for block, lo, hi in (('s22_tabular_pct', 7, 26), ('s22_neural_pct', 50, 111)):
        same(s[block]['min'], lo, 0, block); same(s[block]['max'], hi, 0, block)


def test_model_against_engine():
    """Abstract: the model reproduces simulator mortality within 0.6-7.2 %."""
    e = [abs(v['rel_error_death_pct']) for v in load('validation')['engine_snapshot'].values()]
    same(min(e), 0.6, 1, 'smallest mortality error'); same(max(e), 7.2, 1, 'largest mortality error')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok  ', name)
