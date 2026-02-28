import pandas as pd
import numpy as np
import gc
import time
import os
import json
import logging
import sys
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. НАСТРОЙКИ И ПУТИ
# ==========================================
print("Starting Pipeline v11 FINAL: Calibrated Ensemble with Winsorization")
print("=" * 80)

DATA_DIR = 'data'
PATH_TRAIN_MAIN = os.path.join(DATA_DIR, 'train_main_features.parquet')
PATH_TRAIN_EXTRA = os.path.join(DATA_DIR, 'train_extra_features.parquet')
PATH_TRAIN_TARGET = os.path.join(DATA_DIR, 'train_target.parquet')
PATH_TEST_MAIN = os.path.join(DATA_DIR, 'test_main_features.parquet')
PATH_TEST_EXTRA = os.path.join(DATA_DIR, 'test_extra_features.parquet')
PATH_SAMPLE_SUB = os.path.join(DATA_DIR, 'sample_submit.parquet')
PATH_EXTRA_LIST = 'extra_good_features.csv'

TOP_N_EXTRA = 150
MAX_MISSING_PCT = 0.95

# 🔧 4 POPULAR ТАРГЕТА ДЛЯ АНСАМБЛЯ (инсайт из v10)
POPULAR_ENSEMBLE_TARGETS = [
    'target_3_1',  # Улучшение +0.0109 в v10
    'target_9_6',  # Улучшение +0.0067 в v10
    'target_10_1',  # Улучшение +0.0055 в v10
    'target_9_7',  # Улучшение +0.0074 в v10
]

# 🔧 WINSORIZATION ПРЕДЕЛЫ
WINSORIZE_LOWER = 0.01
WINSORIZE_UPPER = 0.99

# Создание папки для логов
os.makedirs('logs', exist_ok=True)

# FIX для Windows: UTF-8 для консоли
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        import io

        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training_log_v11_final.txt', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ==========================================
# 2. WINSORIZATION ДЛЯ ВЫБРОСОВ
# ==========================================
def apply_winsorization(df, feature_cols, lower=WINSORIZE_LOWER, upper=WINSORIZE_UPPER):
    """
    Ограничивает выбросы на уровне 1-99 перцентиля
    """
    df_wins = df.copy()
    for col in feature_cols:
        if df_wins[col].dtype in ['float32', 'float64', 'int32', 'int64']:
            lower_bound = df_wins[col].quantile(lower)
            upper_bound = df_wins[col].quantile(upper)
            df_wins[col] = np.clip(df_wins[col], lower_bound, upper_bound)
    return df_wins


# ==========================================
# 3. ФУНКЦИЯ СЖАТИЯ ПАМЯТИ
# ==========================================
def reduce_mem_usage(df, verbose=True):
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024 ** 2
    for col in df.columns:
        if col == 'customer_id':
            continue
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type).startswith('int'):
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                else:
                    df[col] = df[col].astype(np.int32)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    end_mem = df.memory_usage().sum() / 1024 ** 2
    if verbose:
        logger.info(
            f"Memory: {start_mem:.2f} MB -> {end_mem:.2f} MB ({100 * (start_mem - end_mem) / start_mem:.1f}% saved)")
    return df


# ==========================================
# 4. ГРУППОВАЯ НАСТРОЙКА ПАРАМЕТРОВ (v8 + v10 инсайты)
# ==========================================
def get_params_for_group(conversion_rate, base_scale, is_ensemble_target=False):
    """
    v11: Параметры на основе v8 + инсайты из v10
    """

    if conversion_rate > 0.05:  # Popular
        if is_ensemble_target:
            # Для ансамбля: чуть больше итераций
            return {
                'iterations': 250,
                'depth': 5,
                'learning_rate': 0.05,
                'scale_pos_weight': base_scale * 1.3,
                'early_stopping_rounds': 30,
                'l2_leaf_reg': 3,
                'subsample': 0.85,
                'colsample_bylevel': 0.85,
                'group': 'popular_ensemble'
            }
        else:
            return {
                'iterations': 200,
                'depth': 5,
                'learning_rate': 0.08,
                'scale_pos_weight': base_scale * 1.2,
                'early_stopping_rounds': 25,
                'l2_leaf_reg': 5,
                'group': 'popular'
            }
    elif conversion_rate > 0.002:  # Medium
        return {
            'iterations': 250,
            'depth': 4,
            'learning_rate': 0.08,
            'scale_pos_weight': base_scale * 1.3,
            'early_stopping_rounds': 30,
            'l2_leaf_reg': 5,
            'group': 'medium'
        }
    else:  # Rare
        return {
            'iterations': 500,
            'depth': 3,
            'learning_rate': 0.03,
            'scale_pos_weight': base_scale * 1.5,
            'early_stopping_rounds': 50,
            'min_data_in_leaf': 10,
            'group': 'rare'
        }


# ==========================================
# 5. ЗАГРУЗКА ДАННЫХ
# ==========================================
logger.info("Loading data...")
t_load = time.time()

logger.info("  - Loading Main features...")
train_main = pd.read_parquet(PATH_TRAIN_MAIN)
test_main = pd.read_parquet(PATH_TEST_MAIN)

logger.info("  - Loading Extra features list...")
if not os.path.exists(PATH_EXTRA_LIST):
    raise FileNotFoundError(f"File {PATH_EXTRA_LIST} not found!")
extra_cols = pd.read_csv(PATH_EXTRA_LIST)['feature'].tolist()[:TOP_N_EXTRA]
logger.info(f"  - Using {len(extra_cols)} features from extra")

logger.info("  - Loading Extra features...")
train_extra = pd.read_parquet(PATH_TRAIN_EXTRA, columns=['customer_id'] + extra_cols)
test_extra = pd.read_parquet(PATH_TEST_EXTRA, columns=['customer_id'] + extra_cols)

logger.info("  - Loading Targets...")
targets = pd.read_parquet(PATH_TRAIN_TARGET)

logger.info(f"Data loading completed in {time.time() - t_load:.2f} sec")

# ==========================================
# 6. СЖАТИЕ И ОБЪЕДИНЕНИЕ
# ==========================================
logger.info("Compressing data types...")
train_main = reduce_mem_usage(train_main, verbose=False)
train_extra = reduce_mem_usage(train_extra, verbose=False)
test_main = reduce_mem_usage(test_main, verbose=False)
test_extra = reduce_mem_usage(test_extra, verbose=False)

logger.info("Merging features...")
train = train_main.merge(train_extra, on='customer_id', how='left')
test = test_main.merge(test_extra, on='customer_id', how='left')

test_ids = test['customer_id'].copy()

del train_main, train_extra, test_main, test_extra
gc.collect()

logger.info(f"Combined Train: {train.shape}")
logger.info(f"Combined Test: {test.shape}")

# ==========================================
# 7. ПОДГОТОВКА ПРИЗНАКОВ + WINSORIZATION
# ==========================================
logger.info("Preparing features...")
feature_cols = [c for c in train.columns if c != 'customer_id']

missing_pct = train[feature_cols].isnull().mean()
good_features = missing_pct[missing_pct < MAX_MISSING_PCT].index.tolist()
logger.info(f"Features before cleaning: {len(feature_cols)}")
logger.info(f"Features after cleaning: {len(good_features)}")

cat_features = [c for c in good_features if 'cat' in c.lower()]
numeric_features = [c for c in good_features if c not in cat_features]
logger.info(f"Categorical features: {len(cat_features)}")
logger.info(f"Numeric features: {len(numeric_features)}")

X = train[good_features].fillna(-999)
X_test = test[good_features].fillna(-999)

# 🔧 WINSORIZATION ДЛЯ ЧИСЛОВЫХ ПРИЗНАКОВ
logger.info(f"Applying Winsorization ({WINSORIZE_LOWER * 100}-{WINSORIZE_UPPER * 100} percentiles)...")
X[numeric_features] = apply_winsorization(X[numeric_features], numeric_features)
X_test[numeric_features] = apply_winsorization(X_test[numeric_features], numeric_features)

for col in cat_features:
    X[col] = X[col].astype('int64')
    X_test[col] = X_test[col].astype('int64')

del train, test
gc.collect()

# ==========================================
# 8. РАЗДЕЛЕНИЕ НА TRAIN/VAL
# ==========================================
X_train, X_val, idx_train, idx_val = train_test_split(X, X.index, test_size=0.2, random_state=42)
logger.info(f"Train size: {len(X_train)}, Val size: {len(X_val)}")

# ==========================================
# 9. ОБУЧЕНИЕ МОДЕЛЕЙ (v11 FINAL)
# ==========================================
logger.info("Starting model training with v11 Final improvements...")
logger.info("=" * 80)

target_cols = [c for c in targets.columns if c != 'customer_id']
predictions_dict = {}
auc_scores_val = []
auc_scores_train = []
target_details = {}
calibration_stats = {'calibrated': 0, 'not_calibrated': 0}
ensemble_stats = {'ensemble': 0, 'single': 0}

t_start = time.time()

for i, target in enumerate(target_cols):
    y_full = targets[target]
    y_train = y_full.loc[idx_train]
    y_val = y_full.loc[idx_val]

    # Пропуск слишком редких классов
    if y_train.sum() < 10:
        logger.warning(f"[{i + 1:02d}/{len(target_cols)}] {target}: skipped (too rare)")
        predictions_dict[target] = np.zeros(len(X_test))
        auc_scores_val.append(0.5)
        auc_scores_train.append(0.5)
        continue

    # Балансировка
    scale = (y_train.shape[0] - y_train.sum()) / y_train.sum()
    conversion_rate = y_train.mean()

    # Определяем тип модели
    is_ensemble_target = target in POPULAR_ENSEMBLE_TARGETS

    # Получаем параметры
    group_params = get_params_for_group(conversion_rate, scale, is_ensemble_target)
    group_name = group_params.pop('group')

    # Определяем группу для отчётности
    if conversion_rate > 0.05:
        report_group = 'popular'
    elif conversion_rate > 0.002:
        report_group = 'medium'
    else:
        report_group = 'rare'

    logger.info(f"[{i + 1:02d}/{len(target_cols)}] {target}: Group={report_group}, "
                f"Conv={conversion_rate:.4f}, Scale={scale:.1f}, "
                f"Ensemble={is_ensemble_target}")

    # ==========================================
    # 🔧 АНСАМБЛЬ ДЛЯ 4 POPULAR ТАРГЕТОВ
    # ==========================================
    if is_ensemble_target:
        logger.info(f"   🤝 Training CatBoost + LightGBM ensemble...")

        # CatBoost
        cb_params = {
            'iterations': group_params['iterations'],
            'depth': group_params['depth'],
            'learning_rate': group_params['learning_rate'],
            'scale_pos_weight': group_params['scale_pos_weight'],
            'early_stopping_rounds': group_params['early_stopping_rounds'],
            'l2_leaf_reg': group_params.get('l2_leaf_reg', 3),
            'subsample': group_params.get('subsample', 0.85),
            'colsample_bylevel': group_params.get('colsample_bylevel', 0.85),
            'loss_function': 'Logloss',
            'eval_metric': 'AUC',
            'verbose': 0,
            'random_seed': 42,
            'cat_features': cat_features,
            'thread_count': -1,
            'use_best_model': True
        }

        cb_model = CatBoostClassifier(**cb_params)
        cb_model.fit(X_train, y_train, eval_set=(X_val, y_val))

        # LightGBM
        lgb_params = {
            'n_estimators': group_params['iterations'],
            'max_depth': group_params['depth'],
            'learning_rate': group_params['learning_rate'],
            'scale_pos_weight': group_params['scale_pos_weight'],
            'verbose': -1,
            'random_state': 42,
            'subsample': group_params.get('subsample', 0.85),
            'colsample_bytree': group_params.get('colsample_bylevel', 0.85),
            'reg_lambda': group_params.get('l2_leaf_reg', 3)
        }

        lgb_model = LGBMClassifier(**lgb_params)
        lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

        # Усреднение (CatBoost 60% + LightGBM 40%)
        cb_val_pred = cb_model.predict_proba(X_val)[:, 1]
        lgb_val_pred = lgb_model.predict_proba(X_val)[:, 1]
        val_pred = 0.6 * cb_val_pred + 0.4 * lgb_val_pred

        cb_test_pred = cb_model.predict_proba(X_test)[:, 1]
        lgb_test_pred = lgb_model.predict_proba(X_test)[:, 1]
        test_pred = 0.6 * cb_test_pred + 0.4 * lgb_test_pred

        logger.info(f"   CB Val_AUC={roc_auc_score(y_val, cb_val_pred):.4f}, "
                    f"LGB Val_AUC={roc_auc_score(y_val, lgb_val_pred):.4f}")

        ensemble_stats['ensemble'] += 1

        # Очистка LightGBM
        del lgb_model, lgb_val_pred, lgb_test_pred
        base_model = cb_model  # Для калибровки используем CatBoost

    else:
        # ==========================================
        # ТОЛЬКО CATBOOST (остальные 37 таргетов)
        # ==========================================
        logger.info(f"   Training CatBoost (single model)...")

        cb_params = {
            'iterations': group_params['iterations'],
            'depth': group_params['depth'],
            'learning_rate': group_params['learning_rate'],
            'scale_pos_weight': group_params['scale_pos_weight'],
            'early_stopping_rounds': group_params['early_stopping_rounds'],
            'l2_leaf_reg': group_params.get('l2_leaf_reg', 5),
            'subsample': group_params.get('subsample', 0.8),
            'colsample_bylevel': group_params.get('colsample_bylevel', 0.8),
            'loss_function': 'Logloss',
            'eval_metric': 'AUC',
            'verbose': 0,
            'random_seed': 42,
            'cat_features': cat_features,
            'thread_count': -1,
            'use_best_model': True
        }

        cb_model = CatBoostClassifier(**cb_params)
        cb_model.fit(X_train, y_train, eval_set=(X_val, y_val))

        val_pred = cb_model.predict_proba(X_val)[:, 1]
        test_pred = cb_model.predict_proba(X_test)[:, 1]

        ensemble_stats['single'] += 1
        base_model = cb_model

    # ==========================================
    # 🔧 КАЛИБРОВКА ВЕРОЯТНОСТЕЙ (Platt Scaling)
    # ==========================================
    # Применяем калибровку для всех таргетов (инсайт из методики)
    use_calibration = True  # Можно отключить для экономии времени

    if use_calibration:
        logger.info(f"   📐 Applying Platt Scaling calibration...")

        try:
            calibrated_model = CalibratedClassifierCV(base_model, method='sigmoid', cv=3)
            calibrated_model.fit(X_train, y_train)

            # Калиброванные предсказания
            val_pred_calibrated = calibrated_model.predict_proba(X_val)[:, 1]
            test_pred_calibrated = calibrated_model.predict_proba(X_test)[:, 1]

            # Проверяем, улучшила ли калибровка
            auc_before = roc_auc_score(y_val, val_pred)
            auc_after = roc_auc_score(y_val, val_pred_calibrated)

            if auc_after >= auc_before - 0.001:  # Используем калибровку, если не хуже
                val_pred = val_pred_calibrated
                test_pred = test_pred_calibrated
                calibration_stats['calibrated'] += 1
                logger.info(f"   ✅ Calibration: {auc_before:.4f} → {auc_after:.4f}")
            else:
                calibration_stats['not_calibrated'] += 1
                logger.info(f"   ⚠️ Calibration skipped (no improvement): {auc_before:.4f} → {auc_after:.4f}")
        except Exception as e:
            logger.warning(f"   ⚠️ Calibration failed: {str(e)}, using raw predictions")
            calibration_stats['not_calibrated'] += 1

    # ==========================================
    # ОЦЕНКА НА VALIDATION
    # ==========================================
    score_val = roc_auc_score(y_val, val_pred)
    train_pred = base_model.predict_proba(X_train)[:, 1]
    score_train = roc_auc_score(y_train, train_pred)

    auc_scores_val.append(score_val)
    auc_scores_train.append(score_train)

    # Сохраняем детали
    target_details[target] = {
        'conversion_rate': conversion_rate,
        'scale': scale,
        'group': report_group,
        'auc_val': score_val,
        'auc_train': score_train,
        'gap': score_train - score_val,
        'best_iteration': base_model.best_iteration_ if hasattr(base_model, 'best_iteration_') else None,
        'ensemble_used': is_ensemble_target,
        'calibration_applied': calibration_stats['calibrated'] > 0
    }

    # Конвертация в Log-Odds
    epsilon = 1e-7
    test_pred = np.clip(test_pred, epsilon, 1 - epsilon)
    log_odds = np.log(test_pred / (1 - test_pred))
    predictions_dict[target] = log_odds

    logger.info(f"   ✅ Val_AUC={score_val:.4f}, Train_AUC={score_train:.4f}, "
                f"Gap={score_train - score_val:.4f}, BestIter={base_model.best_iteration_}")

    # Очистка памяти
    del cb_model, base_model, val_pred, test_pred, train_pred
    if 'cb_val_pred' in locals():
        del cb_val_pred, cb_test_pred
    if 'val_pred_calibrated' in locals():
        del val_pred_calibrated, test_pred_calibrated
    gc.collect()

total_time = (time.time() - t_start) / 60
logger.info("=" * 80)
logger.info(f"Training completed in {total_time:.1f} minutes!")

# ==========================================
# 10. ФИНАЛЬНАЯ СТАТИСТИКА
# ==========================================
logger.info("=" * 80)
logger.info(f"Mean AUC (VALIDATION): {np.mean(auc_scores_val):.4f}")
logger.info(f"Mean AUC (TRAIN):      {np.mean(auc_scores_train):.4f}")
logger.info(f"Gap (Train - Val):     {np.mean(auc_scores_train) - np.mean(auc_scores_val):.4f}")
logger.info(f"Min AUC (Val):         {np.min(auc_scores_val):.4f}")
logger.info(f"Max AUC (Val):         {np.max(auc_scores_val):.4f}")
logger.info(f"Std AUC (Val):         {np.std(auc_scores_val):.4f}")

logger.info("\n📊 IMPROVEMENTS APPLIED:")
logger.info(f"  Winsorization: {len(numeric_features)} numeric features")
logger.info(f"  Ensemble targets: {ensemble_stats['ensemble']} (Popular)")
logger.info(f"  Single model targets: {ensemble_stats['single']}")
logger.info(f"  Calibrated targets: {calibration_stats['calibrated']}")
logger.info(f"  Non-calibrated targets: {calibration_stats['not_calibrated']}")

logger.info("\n📈 Group statistics (VALIDATION):")
group_aucs = {'popular': [], 'medium': [], 'rare': []}
for target, details in target_details.items():
    group_aucs[details['group']].append(details['auc_val'])

for group_name, scores in group_aucs.items():
    if scores:
        logger.info(f"  {group_name.upper()}: {len(scores)} targets, "
                    f"Mean AUC={np.mean(scores):.4f}, Std={np.std(scores):.4f}")

# ==========================================
# 11. СОХРАНЕНИЕ КОНФИГУРАЦИИ
# ==========================================
logger.info("Saving configuration...")

config = {
    'version': 'v11_final',
    'date': time.strftime('%Y-%m-%d %H:%M:%S'),
    'features_total': len(good_features),
    'extra_features_used': TOP_N_EXTRA,
    'cat_features': len(cat_features),
    'numeric_features': len(numeric_features),
    'train_rows': len(X_train),
    'val_rows': len(X_val),
    'test_rows': len(X_test),
    'popular_ensemble_targets': POPULAR_ENSEMBLE_TARGETS,
    'winsorization': {'lower': WINSORIZE_LOWER, 'upper': WINSORIZE_UPPER},
    'results': {
        'macro_auc_val': np.mean(auc_scores_val),
        'macro_auc_train': np.mean(auc_scores_train),
        'gap': np.mean(auc_scores_train) - np.mean(auc_scores_val),
        'min_auc_val': np.min(auc_scores_val),
        'max_auc_val': np.max(auc_scores_val),
        'std_auc_val': np.std(auc_scores_val),
        'training_time_minutes': total_time
    },
    'improvements': {
        'ensemble_count': ensemble_stats['ensemble'],
        'single_count': ensemble_stats['single'],
        'calibrated_count': calibration_stats['calibrated'],
        'non_calibrated_count': calibration_stats['not_calibrated']
    },
    'group_stats': {k: {'count': len(v), 'mean_auc': np.mean(v) if v else 0} for k, v in group_aucs.items()},
    'target_details': target_details
}

with open('config_log_v11_final.json', 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)

logger.info("Configuration saved to config_log_v11_final.json")

# ==========================================
# 12. СОЗДАНИЕ SUBMISSION
# ==========================================
logger.info("Creating submission file...")

submit = pd.DataFrame()
submit['customer_id'] = test_ids

sample = pd.read_parquet(PATH_SAMPLE_SUB)
required_cols = sample.columns.tolist()

for col in required_cols:
    if col == 'customer_id':
        continue
    target_name = col.replace('predict', 'target')
    submit[col] = predictions_dict.get(target_name, np.zeros(len(X_test)))

output_file = 'submission_v11_final.parquet'
submit.to_parquet(output_file, index=False)
logger.info(f"✅ File saved: {output_file}")
logger.info(f"   Format: {submit.shape}")
logger.info("Sample values:")
logger.info(f"\n{submit[['customer_id', 'predict_1_1', 'predict_10_1']].head()}")

logger.info("=" * 80)
logger.info("PIPELINE V11 FINAL COMPLETED SUCCESSFULLY!")
logger.info("=" * 80)

# Финальный вывод в консоль
print("\n" + "=" * 80)
print(f"🏆 FINAL MACRO AUC (VALIDATION): {np.mean(auc_scores_val):.4f}")
print(f"   FINAL MACRO AUC (TRAIN):      {np.mean(auc_scores_train):.4f}")
print(f"   GAP (Train - Val):            {np.mean(auc_scores_train) - np.mean(auc_scores_val):.4f}")
print(f"   ENSEMBLE TARGETS:             {ensemble_stats['ensemble']}")
print(f"   CALIBRATED TARGETS:           {calibration_stats['calibrated']}")
print(f"   Training time:                {total_time:.1f} minutes")
print("=" * 80)