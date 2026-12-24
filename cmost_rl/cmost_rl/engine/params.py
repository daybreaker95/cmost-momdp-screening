"""Engine parameter bundle for cmost_rl.

`prepare_simulation_params(n)` reproduces, verbatim, the natural-history
parameter preparation of `calculate_sub.py` (as in
`cmost_engine/engine_params.py`) for the CMOST13 settings:
screening OFF, polyp / cancer surveillance OFF.  Colonoscopies are then
performed ONLY by the policy hook of `NumberCrunching_policy`, so every
colonoscopy in a run is a decision of the policy under study.

The population draw (individual_risk, gender, mortality-matrix permutations)
consumes numpy's *global* RNG: seed it before calling so that arms run on
identical populations (paired evaluation).
"""
from __future__ import annotations

import copy
import importlib.util
import os

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_DIR = os.path.join(_THIS_DIR, 'settings')


def load_settings(name: str = 'CMOST13') -> dict:
    """Deep copy of the settings dict in engine/settings/<name>.py."""
    path = os.path.join(SETTINGS_DIR, f'{name}.py')
    spec = importlib.util.spec_from_file_location(f'_cmost_settings_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return copy.deepcopy(mod.settings)


def prepare_simulation_params(n_patients: int = 100_000, settings_name: str = 'CMOST13') -> dict:
    variables = load_settings(settings_name)
    n = int(n_patients)
    variables['Number_patients'] = n

    variables['Screening']['Mode'] = 'off'
    variables['Polyp_Surveillance'] = 'off'
    variables['Cancer_Surveillance'] = 'off'
    variables['SpecialText'] = ''
    variables['SpecialFlag'] = 'off'

    # Direct cancer rate: 20 -> 150 element linear interpolation (step 5)
    direct_cancer_rate = np.zeros((2, 150))
    src_rate = np.atleast_2d(np.array(variables['DirectCancerRate'], dtype=float))
    counter = 0
    for x1 in range(19):
        for x2 in range(1, 6):
            direct_cancer_rate[0, counter] = (src_rate[0, x1] * (5 - x2) + src_rate[0, x1 + 1] * (x2 - 1)) / 4.0
            direct_cancer_rate[1, counter] = (src_rate[1, x1] * (5 - x2) + src_rate[1, x1 + 1] * (x2 - 1)) / 4.0
            counter += 1
    direct_cancer_rate[0, counter:] = src_rate[0, -1]
    direct_cancer_rate[1, counter:] = src_rate[1, -1]
    direct_cancer_speed = variables['DirectCancerSpeed']

    stage_variables = {}
    stage_variables['Progression'] = np.array(variables['Progression'], dtype=float)
    fast_cancer_src = np.array(variables['FastCancer'], dtype=float)
    fast_cancer = np.zeros(10)
    fast_cancer[:len(fast_cancer_src)] = fast_cancer_src
    fast_cancer[5:10] = 0
    stage_variables['FastCancer'] = fast_cancer
    stage_variables['Healing'] = np.array(variables['Healing'], dtype=float)
    stage_variables['Symptoms'] = np.array(variables['Symptoms'], dtype=float)
    stage_variables['Colo_Detection'] = np.array(variables['Colo_Detection'], dtype=float)
    stage_variables['RectoSigmo_Detection'] = np.array(variables['RectoSigmo_Detection'], dtype=float)
    stage_variables['Mortality'] = np.array(variables['Mortality'], dtype=float)

    dwell_speed = 'Slow'   # calculate_sub.py: DwellSpeed is always overridden to 'Slow'

    location = {
        'NewPolyp': np.array(variables['Location_NewPolyp'], dtype=float),
        'DirectCa': np.array(variables['Location_DirectCa'], dtype=float),
        'EarlyProgression': np.array(variables['Location_EarlyProgression'], dtype=float),
        'AdvancedProgression': np.array(variables['Location_AdvancedProgression'], dtype=float),
        'CancerProgression': np.array(variables['Location_CancerProgression'], dtype=float),
        'CancerSymptoms': np.array(variables['Location_CancerSymptoms'], dtype=float),
        'ColoDetection': np.array(variables['Location_ColoDetection'], dtype=float),
        'RectoSigmoDetection': np.array(variables['Location_RectoSigmoDetection'], dtype=float),
        'ColoReach': np.array(variables['Location_ColoReach'], dtype=float),
        'RectoSigmoReach': np.array(variables['Location_RectoSigmoReach'], dtype=float),
    }

    female = {
        'fraction_female': variables['fraction_female'],
        'new_polyp_female': variables['new_polyp_female'],
        'early_progression_female': variables['early_progression_female'],
        'advanced_progression_female': variables['advanced_progression_female'],
        'symptoms_female': variables['symptoms_female'],
    }

    cost = dict(variables['Cost'])
    cs = variables['Cost']
    cost_stage = {
        'Initial': [cs['Initial_I'], cs['Initial_II'], cs['Initial_III'], cs['Initial_IV']],
        'Cont': [cs['Cont_I'], cs['Cont_II'], cs['Cont_III'], cs['Cont_IV']],
        'Final': [cs['Final_I'], cs['Final_II'], cs['Final_III'], cs['Final_IV']],
        'Final_oc': [cs['Final_oc_I'], cs['Final_oc_II'], cs['Final_oc_III'], cs['Final_oc_IV']],
        'FutInitial': [cs['FutInitial_I'], cs['FutInitial_II'], cs['FutInitial_III'], cs['FutInitial_IV']],
        'FutCont': [cs['FutCont_I'], cs['FutCont_II'], cs['FutCont_III'], cs['FutCont_IV']],
        'FutFinal': [cs['FutFinal_I'], cs['FutFinal_II'], cs['FutFinal_III'], cs['FutFinal_IV']],
        'FutFinal_oc': [cs['FutFinal_oc_I'], cs['FutFinal_oc_II'], cs['FutFinal_oc_III'], cs['FutFinal_oc_IV']],
    }

    risc = {
        'Colonoscopy_RiscPerforation': variables['Colonoscopy_RiscPerforation'],
        'Rectosigmo_Perforation': variables['Rectosigmo_Perforation'],
        'Colonoscopy_RiscSerosaBurn': variables['Colonoscopy_RiscSerosaBurn'],
        'Colonoscopy_RiscBleedingTransfusion': variables['Colonoscopy_RiscBleedingTransfusion'],
        'Colonoscopy_RiscBleeding': variables['Colonoscopy_RiscBleeding'],
        'DeathPerforation': variables['DeathPerforation'],
        'DeathBleedingTransfusion': variables['DeathBleedingTransfusion'],
    }

    special_text = ' ' * 25
    flag = {
        'Polyp_Surveillance': (variables.get('Polyp_Surveillance', 'off') == 'on'),
        'Cancer_Surveillance': (variables.get('Cancer_Surveillance', 'off') == 'on'),
        'SpecialFlag': False,
        'Screening': False,
        'Correlation': (variables.get('RiskCorrelation', 'on') == 'on'),
        'Schoen': False, 'Holme': False, 'Segnan': False, 'Atkin': False,
        'perfect': False, 'Mock': False, 'Kolo1': False, 'Kolo2': False,
        'Kolo3': False, 'Po55': False, 'treated': False, 'AllPolypFollowUp': False,
    }

    screening_test = np.zeros((7, 8))
    col_vars = list(variables['Screening']['Colonoscopy'])
    screening_test[0, :] = [col_vars[0], col_vars[1], 0, col_vars[2], col_vars[3], col_vars[4], col_vars[5], col_vars[6]]
    screening_test[1, :] = variables['Screening']['Rectosigmoidoscopy']
    screening_test[2, :] = variables['Screening']['FOBT']
    screening_test[3, :] = variables['Screening']['I_FOBT']
    screening_test[4, :] = variables['Screening']['Sept9_HiSens']
    screening_test[5, :] = variables['Screening']['Sept9_HiSpec']
    screening_test[6, :] = variables['Screening']['other']
    screening_matrix = np.zeros(1000, dtype=int)

    sensitivity = np.zeros((8, 10))
    sensitivity[2, :] = np.array(variables['Screening']['FOBT_Sens'], dtype=float)
    sensitivity[3, :] = np.array(variables['Screening']['I_FOBT_Sens'], dtype=float)
    sensitivity[4, :] = np.array(variables['Screening']['Sept9_HiSens_Sens'], dtype=float)
    sensitivity[5, :] = np.array(variables['Screening']['Sept9_HiSpec_Sens'], dtype=float)
    sensitivity[6, :] = np.array(variables['Screening']['other_Sens'], dtype=float)

    prog = np.array(variables['Progression'], dtype=float)
    early_p = np.array(variables['EarlyProgression'], dtype=float)
    adv_p = np.array(variables['AdvancedProgression'], dtype=float)
    age_progression = np.zeros((6, 150))
    age_progression[0, :] = early_p * prog[0]
    age_progression[1, :] = early_p * prog[1]
    age_progression[2, :] = early_p * prog[2]
    age_progression[3, :] = early_p * prog[3]
    age_progression[4, :] = adv_p * prog[4]
    age_progression[5, :] = adv_p * prog[5]

    new_polyp = np.array(variables['NewPolyp'], dtype=float)
    colonoscopy_likelyhood = np.array(variables['ColonoscopyLikelyhood'], dtype=float)

    # population draw (global RNG)
    src_individual_risk = np.array(variables['IndividualRisk'], dtype=float)
    rand_indices = np.random.randint(0, len(src_individual_risk), size=n)
    individual_risk = src_individual_risk[rand_indices]
    rand_gender = np.random.random(n)
    gender_arr = np.where(rand_gender < female['fraction_female'], 2, 1).astype(float)
    rand_pref = np.random.randint(0, 1000, size=n)
    screening_preference = screening_matrix[rand_pref]

    risk_dist = {
        'EarlyRisk': np.array(variables['EarlyRisk'], dtype=float),
        'AdvancedRisk': np.array(variables['AdvRisk'], dtype=float),
    }

    # mortality matrix (4 x 100 x 1000, SEER based)
    survival_tmp = np.array([100, 82.4, 74.6, 69.5, 65.9, 63.3, 61.5, 60, 58.9, 58, 57.3]) / 100.0
    surf = np.zeros(21)
    counter = 0
    for x1 in range(5):
        for x2 in range(1, 5):
            surf[counter] = survival_tmp[x1] * (5 - x2) / 4.0 + survival_tmp[x1 + 1] * (x2 - 1) / 4.0
            counter += 1
    surf[counter] = survival_tmp[5]
    surf = 1.0 - surf
    mortality_correction = np.array(variables['MortalityCorrectionGraph'], dtype=float) - 1.0
    mortality_matrix = np.full((4, 100, 1000), 25, dtype=int)
    mortality_params = stage_variables['Mortality']
    for f in range(4):
        factor = mortality_params[f + 6] / (1.0 - survival_tmp[5])
        surf2 = surf * factor
        surf4 = surf2 * surf2
        for y_idx in range(100):
            corr_val = mortality_correction[y_idx]
            denom = (surf2 * corr_val) + surf2
            term = np.zeros_like(surf2)
            mask = denom != 0
            term[mask] = (surf2[mask] * corr_val) / denom[mask]
            mort_temp = surf2 + term * (1.0 - surf4)
            mort_temp2 = np.clip(mort_temp[1:21], None, 1.0)
            ind_start = 0
            for g in range(20):
                ind_end = int(round(mort_temp2[g] * 1000))
                ind_end = max(1, min(1000, ind_end))
                if ind_start < ind_end:
                    mortality_matrix[f, y_idx, ind_start:ind_end] = g + 1
                ind_start = ind_end
                if ind_start >= 1000:
                    break
                if g == 19:
                    val_limit = int(round(mort_temp2[g] * 1000))
                    if val_limit < 1000:
                        mortality_matrix[f, y_idx, val_limit:] = 25
            mortality_matrix[f, y_idx, :] = np.random.permutation(mortality_matrix[f, y_idx, :])

    life_table = np.array(variables['LifeTable'], dtype=float)

    stage_duration = np.array([
        [1, 0, 0, 0],
        [0.468, 0.532, 0, 0],
        [0.25, 0.398, 0.352, 0],
        [0.162, 0.22, 0.275, 0.343],
    ])
    tx1 = np.array([
        [0.442, 0.490, 0.010, 0.003], [0.413, 0.515, 0.017, 0.006], [0.385, 0.533, 0.028, 0.010],
        [0.716, 1.091, 0.083, 0.032], [0.662, 1.101, 0.118, 0.050], [0.913, 1.645, 0.243, 0.111],
        [0.833, 1.616, 0.321, 0.158], [1.004, 2.087, 0.546, 0.288], [0.899, 1.992, 0.675, 0.380],
        [0.996, 2.344, 1.012, 0.605], [1.223, 3.049, 1.654, 1.047], [1.670, 4.396, 2.960, 1.979],
        [1.571, 4.352, 3.598, 2.532], [1.233, 3.587, 3.604, 2.663], [0.668, 2.036, 2.464, 1.907],
        [0.405, 1.289, 1.864, 1.508], [0.274, 0.910, 1.560, 1.317], [0.231, 0.800, 1.615, 1.420],
        [0.146, 0.527, 1.243, 1.137], [0.123, 0.461, 1.267, 1.204], [0.069, 0.270, 0.856, 0.843],
        [0.059, 0.236, 0.863, 0.881], [0.025, 0.104, 0.434, 0.458], [0.021, 0.091, 0.434, 0.473],
        [0.018, 0.080, 0.434, 0.488],
    ])

    location_matrix = np.zeros((2, 1000), dtype=int)
    loc_counter = 0
    total_np = np.sum(location['NewPolyp'])
    for f in range(13):
        ende = min(int(round((np.sum(location['NewPolyp'][:f + 1]) / total_np) * 1000)), 1000)
        if ende > loc_counter:
            location_matrix[0, loc_counter:ende] = f + 1
            loc_counter = ende
    loc_counter = 0
    total_dc = np.sum(location['DirectCa'])
    for f in range(13):
        ende = min(int(round((np.sum(location['DirectCa'][:f + 1]) / total_dc) * 1000)), 1000)
        if ende > loc_counter:
            location_matrix[1, loc_counter:ende] = f + 1
            loc_counter = ende

    return dict(
        p=10, n=n, stage_variables=stage_variables, location=location, cost=cost,
        cost_stage=cost_stage, risc=risc, flag=flag, special_text=special_text, female=female,
        sensitivity=sensitivity, screening_test=screening_test, screening_preference=screening_preference,
        age_progression=age_progression, new_polyp=new_polyp, colonoscopy_likelyhood=colonoscopy_likelyhood,
        individual_risk=individual_risk, risk_dist=risk_dist, gender_arr=gender_arr, life_table=life_table,
        mortality_matrix=mortality_matrix, location_matrix=location_matrix, stage_duration=stage_duration,
        tx1=tx1, direct_cancer_rate=direct_cancer_rate, direct_cancer_speed=direct_cancer_speed,
        dwell_speed=dwell_speed,
    )


def engine_args(p: dict) -> list:
    """Positional argument list of NumberCrunching_policy for a param bundle."""
    return [p['p'], p['stage_variables'], p['location'], p['cost'], p['cost_stage'],
            p['risc'], p['flag'], p['special_text'], p['female'], p['sensitivity'],
            p['screening_test'], p['screening_preference'], p['age_progression'],
            p['new_polyp'], p['colonoscopy_likelyhood'], p['individual_risk'],
            p['risk_dist'], p['gender_arr'], p['life_table'], p['mortality_matrix'],
            p['location_matrix'], p['stage_duration'], p['tx1'],
            p['direct_cancer_rate'], p['direct_cancer_speed'], p['dwell_speed']]


def individual_risk_pool(settings_name: str = 'CMOST13') -> np.ndarray:
    return np.asarray(load_settings(settings_name)['IndividualRisk'], float)
