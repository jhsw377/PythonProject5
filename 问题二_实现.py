import os
import math
import warnings
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

try:
	import matplotlib.pyplot as plt
	HAS_MPL = True
except Exception:
	HAS_MPL = False

try:
	from sklearn.linear_model import LogisticRegression
	HAS_SK = True
except Exception:
	HAS_SK = False

warnings.filterwarnings("ignore")


# ------------------------------
# 配置区（可根据需要调整）
# ------------------------------
DATA_PATH = "版本1.2.csv"
ID_COL = "孕妇代码"
GA_DAYS_COL = "孕周（天）"  # 使用最后一列（天）
BMI_COL = "孕妇BMI"          # 注意：该列看起来是标准化值，可能非真实BMI
Y_CONC_COL = "Y染色体浓度"
FAIL_COL: Optional[str] = None  # 若有失败列名可填写，如 "是否失败"；若无则保持 None

# 成功阈值（达标）
Y_THRESHOLD = 0.04
# 失败计入上界/下界的两端处理标志（无失败列时不起作用）
FAIL_TREATED_AS_NOT_PASS = True

# 分组参数
USE_CLINICAL_BMI_BINS = False  # 若 BMI 已标准化，则使用分位数组更合理
NUM_QUANTILE_GROUPS = 5        # 分位数组个数
CLINICAL_BMI_BINS = [20, 28, 32, 36, 40, np.inf]
CLINICAL_BMI_LABELS = ["[20,28)", "[28,32)", "[32,36)", "[36,40)", "[40,+)"]

# KM 分位阈值
TAU_LIST = [0.90]  # 可扩展为 [0.85, 0.90, 0.95]
# 风险函数权重
W_EARLY = 1.0
W_LATE = 2.0  # 过晚惩罚更高
W_ERR = 1.0
# 早期边界（天）：12周 = 84天
T0_DAYS = 84.0

# 敏感性：阈值扰动
THRESH_PERTURB = [0.038, 0.042]

# 网格（天）用于求最优 t**
GRID_STEP_DAYS = 3.5  # 半周粒度

# Bootstrap 次数（KM t* 的CI）
N_BOOT = 300
RANDOM_STATE = 42

# 近似周数映射：将 GA 标准化值线性映射到 [10, 25] 周（基于5%-95%分位）
APPROX_WEEKS_MIN = 10.0
APPROX_WEEKS_MAX = 25.0
APPROX_Q_LOW = 0.05
APPROX_Q_HIGH = 0.95


# ------------------------------
# 工具函数
# ------------------------------

def read_data(path: str) -> pd.DataFrame:
	if not os.path.exists(path):
		raise FileNotFoundError(f"未找到数据文件: {path}")
	df = pd.read_csv(path)
	return df


def is_bmi_standardized(series: pd.Series) -> bool:
	"""简单启发式：若绝大多数值在 [-5, 5] 内且包含负数，认为是标准化BMI。"""
	values = series.dropna().values
	if len(values) == 0:
		return False
	frac_in_range = np.mean((values >= -5) & (values <= 5))
	return (frac_in_range > 0.95) and (np.min(values) < 0)


def make_bmi_groups(df: pd.DataFrame) -> pd.Series:
	bmi = df[BMI_COL]
	if USE_CLINICAL_BMI_BINS and (not is_bmi_standardized(bmi)):
		bins = CLINICAL_BMI_BINS
		labels = CLINICAL_BMI_LABELS
		return pd.cut(bmi, bins=bins, labels=labels, right=False, include_lowest=True)
	else:
		# 使用分位数组
		try:
			q = np.linspace(0, 1, NUM_QUANTILE_GROUPS + 1)
			edges = np.unique(np.quantile(bmi.dropna(), q))
			# 保证至少两段
			if len(edges) < 3:
				# 退化到固定分割
				edges = np.linspace(bmi.min(), bmi.max(), NUM_QUANTILE_GROUPS + 1)
			labels = [f"Q{i+1}" for i in range(len(edges) - 1)]
			return pd.cut(bmi, bins=edges, labels=labels, include_lowest=True, duplicates='drop')
		except Exception:
			# 兜底：等宽分箱
			edges = np.linspace(bmi.min(), bmi.max(), NUM_QUANTILE_GROUPS + 1)
			labels = [f"Q{i+1}" for i in range(NUM_QUANTILE_GROUPS)]
			return pd.cut(bmi, bins=edges, labels=labels, include_lowest=True)


def determine_effective_pass(row: pd.Series, y_threshold: float) -> int:
	"""返回 1=有效达标, 0=未达标或失败/缺失。"""
	# 失败列处理
	if FAIL_COL is not None and FAIL_COL in row.index:
		fail = row[FAIL_COL]
		try:
			is_fail = int(fail) == 1
		except Exception:
			is_fail = (pd.notna(fail) and str(fail).strip() != "0")
		if is_fail:
			return 0
	# Y 浓度
	y = row.get(Y_CONC_COL, np.nan)
	if pd.isna(y):
		return 0
	return int(float(y) >= y_threshold)


def construct_subject_events(df: pd.DataFrame, y_threshold: float) -> pd.DataFrame:
	"""按孕妇构造首次达标时间 T_i 和删失标记 δ_i。ou
	返回表包含列：ID, T, delta, group, max_time
	"""
	needed = [ID_COL, GA_DAYS_COL, BMI_COL, Y_CONC_COL]
	missing = [c for c in needed if c not in df.columns]
	if missing:
		raise ValueError(f"缺少必要列: {missing}")

	# 复制并确保排序
	df2 = df[[ID_COL, GA_DAYS_COL, BMI_COL, Y_CONC_COL] + ([FAIL_COL] if FAIL_COL else [])].copy()
	df2 = df2.dropna(subset=[ID_COL, GA_DAYS_COL])
	# 统一类型
	df2[GA_DAYS_COL] = pd.to_numeric(df2[GA_DAYS_COL], errors='coerce')
	df2[Y_CONC_COL] = pd.to_numeric(df2[Y_CONC_COL], errors='coerce')
	df2 = df2.dropna(subset=[GA_DAYS_COL])
	df2 = df2.sort_values([ID_COL, GA_DAYS_COL])

	# 分组标签
	groups = make_bmi_groups(df2)
	df2['__group__'] = groups.astype(str)

	# 有效达标标记
	df2['__pass__'] = df2.apply(lambda r: determine_effective_pass(r, y_threshold), axis=1)

	events = []
	for pid, g in df2.groupby(ID_COL):
		g = g.sort_values(GA_DAYS_COL)
		pass_rows = g[g['__pass__'] == 1]
		if len(pass_rows) > 0:
			T = float(pass_rows.iloc[0][GA_DAYS_COL])
			delta = 1
		else:
			T = float(g[GA_DAYS_COL].max())
			delta = 0
		grp = str(g['__group__'].iloc[0])
		max_time = float(g[GA_DAYS_COL].max())
		events.append({
			"ID": pid,
			"T": T,
			"delta": delta,
			"group": grp,
			"max_time": max_time,
		})

	return pd.DataFrame(events)


def build_week_mapper(df_all: pd.DataFrame) -> callable:
	"""基于全体样本 GA 的5%-95%分位线性映射到 [10,25] 周，超出范围剪切。"""
	q_low = float(df_all[GA_DAYS_COL].quantile(APPROX_Q_LOW))
	q_high = float(df_all[GA_DAYS_COL].quantile(APPROX_Q_HIGH))
	if not np.isfinite(q_low) or not np.isfinite(q_high) or q_high <= q_low:
		# 兜底：使用最小/最大
		q_low = float(df_all[GA_DAYS_COL].min())
		q_high = float(df_all[GA_DAYS_COL].max())
		numer = APPROX_WEEKS_MAX - APPROX_WEEKS_MIN
		denom = (q_high - q_low) if (q_high > q_low) else 1.0
	else:
		numer = APPROX_WEEKS_MAX - APPROX_WEEKS_MIN
		denom = q_high - q_low
	def mapper(t: Optional[float]) -> Optional[float]:
		if t is None or (not np.isfinite(t)):
			return None
		w = APPROX_WEEKS_MIN + (float(t) - q_low) * numer / denom
		return float(np.clip(w, APPROX_WEEKS_MIN, APPROX_WEEKS_MAX))
	return mapper


def group_bmi_interval(df_all: pd.DataFrame, group_name: str) -> Tuple[Optional[float], Optional[float]]:
	"""返回该组在数据中的 BMI 最小值与最大值（用于结果展示）。"""
	df_g = df_all[df_all['__group__'] == str(group_name)]
	if len(df_g) == 0:
		return None, None
	bmin = pd.to_numeric(df_g[BMI_COL], errors='coerce').min()
	bmax = pd.to_numeric(df_g[BMI_COL], errors='coerce').max()
	try:
		bmin = float(bmin)
		bmax = float(bmax)
	except Exception:
		return None, None
	return bmin, bmax


def kaplan_meier(times: np.ndarray, events: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
	"""简易 KM 生存函数估计，返回 (t_unique, S(t)).
	输入 times: 事件或删失时间；events: 1=事件, 0=删失
	"""
	order = np.argsort(times)
	t = times[order]
	d = events[order]
	# 唯一时间点
	t_unique = np.unique(t)
	S = []
	n_at_risk = len(t)
	S_val = 1.0
	idx = 0
	for tu in t_unique:
		# 在此时间发生的事件次数与删失次数
		e_at_t = np.sum((t == tu) & (d == 1))
		c_at_t = np.sum((t == tu) & (d == 0))
		if n_at_risk > 0:
			if e_at_t > 0:
				S_val *= (1.0 - e_at_t / n_at_risk)
			S.append(S_val)
			n_at_risk -= (e_at_t + c_at_t)
		else:
			S.append(S_val)
	return t_unique, np.array(S)


def km_find_t_star(t_unique: np.ndarray, S: np.ndarray, tau: float) -> Optional[float]:
	"""根据 KM 的 F(t)=1-S(t) ≥ tau，返回最早 t*。若不可达则返回 None。"""
	F = 1.0 - S
	mask = F >= tau
	if not np.any(mask):
		return None
	idx = np.argmax(mask)
	return float(t_unique[idx])


def bootstrap_t_star(times: np.ndarray, events: np.ndarray, tau: float, n_boot: int = 200,
					  random_state: int = 42) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
	rng = np.random.default_rng(random_state)
	n = len(times)
	T_stars: List[float] = []
	for _ in range(n_boot):
		idx = rng.integers(0, n, size=n)
		tb = times[idx]
		db = events[idx]
		try:
			t_u, S = kaplan_meier(tb, db)
			t_star = km_find_t_star(t_u, S, tau)
			if t_star is not None:
				T_stars.append(t_star)
		except Exception:
			continue
	if len(T_stars) == 0:
		return None, None
	T_stars = np.array(T_stars)
	ci = (np.quantile(T_stars, 0.025), np.quantile(T_stars, 0.975))
	return float(np.median(T_stars)), (float(ci[0]), float(ci[1]))


def fit_logistic_and_tstar(df_group: pd.DataFrame, tau: float) -> Optional[float]:
	"""在检测层面拟合 logit p(t)，求最早 p(t)≥tau 的 t*（网格近似）。"""
	if not HAS_SK:
		return None
	sub = df_group[[GA_DAYS_COL, "__pass__"]].dropna()
	if len(sub) < 30:
		return None
	X = sub[[GA_DAYS_COL]].values
	y = sub["__pass__"].values
	# 加 t 与 t^2
	X2 = np.hstack([X, X ** 2])
	clf = LogisticRegression(max_iter=1000)
	try:
		clf.fit(X2, y)
	except Exception:
		return None
	# 网格搜索最早达到 tau 的时间
	t_min, t_max = float(X.min()), float(X.max())
	grid = np.arange(t_min, t_max + 0.1, GRID_STEP_DAYS)
	Xg = np.vstack([grid, grid ** 2]).T
	p = clf.predict_proba(Xg)[:, 1]
	mask = p >= tau
	if not np.any(mask):
		return None
	idx = np.argmax(mask)
	return float(grid[idx])


def risk_function(t: float, F_interp: callable, w_early: float, w_late: float, w_err: float,
				  t0: float, err_term: float) -> float:
	F_t = float(np.clip(F_interp(t), 0.0, 1.0))
	return w_early * (1.0 - F_t) + w_late * max(0.0, t - t0) + w_err * err_term


def make_F_interpolator(t_unique: np.ndarray, S: np.ndarray) -> callable:
	"""返回 F(t)=1-S(t) 的阶梯插值函数。"""
	F = 1.0 - S
	# 右连续阶梯：使用 np.searchsorted 实现
	def F_interp(t: float) -> float:
		if len(t_unique) == 0:
			return 0.0
		idx = np.searchsorted(t_unique, t, side='right') - 1
		if idx < 0:
			return 0.0
		return float(F[idx])
	return F_interp


def analyze_one_group(df_all: pd.DataFrame, df_events: pd.DataFrame, group_name: str,
					  tau: float) -> Dict[str, object]:
	# 事件数据（个体层面）
	ev = df_events[df_events['group'] == str(group_name)]
	res = {
		"group": group_name,
		"n_subjects": int(len(ev)),
		"t_star_km": None,
		"t_star_km_ci": None,
		"t_star_logit": None,
		"t_star_final": None,
		"ga_star_final_weeks": None,
		"bmi_min": None,
		"bmi_max": None,
	}
	if len(ev) == 0:
		return res
	# 记录BMI区间
	bmin, bmax = group_bmi_interval(df_all, group_name)
	res["bmi_min"], res["bmi_max"] = bmin, bmax
	# KM
	times = ev['T'].values.astype(float)
	events = ev['delta'].values.astype(int)
	if len(times) >= 3:
		t_u, S = kaplan_meier(times, events)
		t_star = km_find_t_star(t_u, S, tau)
		res["t_star_km"] = t_star
		# CI via bootstrap
		med, ci = bootstrap_t_star(times, events, tau, n_boot=min(N_BOOT, max(50, len(times))), random_state=RANDOM_STATE)
		res["t_star_km_ci"] = ci
		F_interp = make_F_interpolator(t_u, S)
	else:
		F_interp = (lambda t: 0.0)
		res["t_star_km"] = None
		res["t_star_km_ci"] = None

	# 逻辑回归（检测层面）
	df_g_all = df_all[df_all['__group__'] == str(group_name)]
	res["t_star_logit"] = fit_logistic_and_tstar(df_g_all, tau)

	# 误差项：用阈值扰动的 t* 带宽近似
	err_band = 0.0
	if len(ev) >= 5 and len(times) >= 3:
		# 3.8%
		ev_038 = construct_subject_events(df_g_all.assign(**{Y_CONC_COL: df_g_all[Y_CONC_COL]}), 0.038)
		if len(ev_038) > 0:
			t_u2, S2 = kaplan_meier(ev_038['T'].values.astype(float), ev_038['delta'].values.astype(int))
			t_star_038 = km_find_t_star(t_u2, S2, tau)
		else:
			t_star_038 = None
		# 4.2%
		ev_042 = construct_subject_events(df_g_all.assign(**{Y_CONC_COL: df_g_all[Y_CONC_COL]}), 0.042)
		if len(ev_042) > 0:
			t_u3, S3 = kaplan_meier(ev_042['T'].values.astype(float), ev_042['delta'].values.astype(int))
			t_star_042 = km_find_t_star(t_u3, S3, tau)
		else:
			t_star_042 = None
		if (t_star_038 is not None) and (t_star_042 is not None):
			err_band = abs(t_star_038 - t_star_042) / 2.0
		else:
			err_band = 0.0

	# 风险最小化（以 KM 为主，若无 KM 用 logit），在数据范围网格搜索
	if len(df_g_all) > 0:
		t_min = float(df_g_all[GA_DAYS_COL].min())
		t_max = float(df_g_all[GA_DAYS_COL].max())
		grid = np.arange(t_min, t_max + 0.1, GRID_STEP_DAYS)
		if len(grid) == 0:
			res["t_star_final"] = res["t_star_km"] or res["t_star_logit"]
		else:
			best_t = None
			best_r = float("inf")
			for t in grid:
				# 采用 KM 的 F(t)，若KM不可用，退化到逻辑回归近似（用 p(t) 替代 F）
				if callable(F_interp):
					F_t = F_interp
				else:
					F_t = (lambda _t: 0.0)
				R_t = risk_function(t,
								  F_t,
								  W_EARLY, W_LATE, W_ERR,
								  T0_DAYS, err_band)
				if R_t < best_r:
					best_r = R_t
					best_t = t
			res["t_star_final"] = best_t

	if res["t_star_final"] is None:
		# 退化：用 t_star_km 或 t_star_logit
		res["t_star_final"] = res["t_star_km"] or res["t_star_logit"]

	if res["t_star_final"] is not None:
		res["ga_star_final_weeks"] = float(res["t_star_final"]) / 7.0

	return res


def main():
	print("加载数据……")
	df = read_data(DATA_PATH)
	print(f"原始样本量: {len(df)}")

	# 基础清洗
	keep_cols = [ID_COL, GA_DAYS_COL, BMI_COL, Y_CONC_COL]
	if FAIL_COL:
		keep_cols.append(FAIL_COL)
	df = df[keep_cols].copy()
	df = df.dropna(subset=[ID_COL, GA_DAYS_COL])
	df[GA_DAYS_COL] = pd.to_numeric(df[GA_DAYS_COL], errors='coerce')
	df[Y_CONC_COL] = pd.to_numeric(df[Y_CONC_COL], errors='coerce')
	df = df.dropna(subset=[GA_DAYS_COL])
	df = df.sort_values([ID_COL, GA_DAYS_COL])

	# 添加组别与达标标记
	print("构建 BMI 分组与达标标记……")
	groups = make_bmi_groups(df)
	df['__group__'] = groups.astype(str)
	df['__pass__'] = df.apply(lambda r: determine_effective_pass(r, Y_THRESHOLD), axis=1)

	# 个体首次达标时间表
	print("构建首次达标时间与删失标记……")
	df_events = construct_subject_events(df, Y_THRESHOLD)
	print(f"受试者数量: {df_events['ID'].nunique()}，分组数: {df_events['group'].nunique()}")

	# 周数近似映射器
	approx_week = build_week_mapper(df)

	# 分组分析
	all_results = []
	for tau in TAU_LIST:
		print(f"按阈值 tau={tau} 计算各组最早时点与风险最优……")
		for grp in sorted(df_events['group'].dropna().unique()):
			res = analyze_one_group(df_all=df, df_events=df_events, group_name=str(grp), tau=tau)
			res['tau'] = tau
			# 添加近似周数（基于标准化 GA 的线性映射）
			res['approx_week_km'] = approx_week(res.get('t_star_km'))
			ci = res.get('t_star_km_ci')
			if isinstance(ci, tuple) and len(ci) == 2 and all([c is not None for c in ci]):
				res['approx_week_km_ci_low'] = approx_week(ci[0])
				res['approx_week_km_ci_high'] = approx_week(ci[1])
			else:
				res['approx_week_km_ci_low'] = None
				res['approx_week_km_ci_high'] = None
			res['approx_week_final'] = approx_week(res.get('t_star_final'))
			res['approx_week_logit'] = approx_week(res.get('t_star_logit'))
			all_results.append(res)

	res_df = pd.DataFrame(all_results)
	res_df['ga_star_km_weeks'] = res_df['t_star_km'].apply(lambda x: (x / 7.0) if pd.notna(x) else np.nan)
	res_df['ga_star_logit_weeks'] = res_df['t_star_logit'].apply(lambda x: (x / 7.0) if pd.notna(x) else np.nan)

	out_csv = "问题二_各组最佳时点与CI1.csv"
	res_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
	print(f"已导出结果: {out_csv}")

	# 可选绘图：每组的 KM F(t)
	if HAS_MPL:
		print("绘制关键图……")
		figdir = "figs_问题二"
		os.makedirs(figdir, exist_ok=True)
		for grp in sorted(df_events['group'].dropna().unique()):
			ev = df_events[df_events['group'] == str(grp)]
			if len(ev) < 3:
				continue
			t_u, S = kaplan_meier(ev['T'].values.astype(float), ev['delta'].values.astype(int))
			F = 1.0 - S
			plt.figure(figsize=(6,4))
			plt.step(t_u/7.0, F, where='post', label='F(t) 达标累计概率')
			for tau in TAU_LIST:
				plt.axhline(y=tau, color='r', linestyle='--', alpha=0.6, label=f"tau={tau}")
			plt.xlabel("孕周（周）")
			plt.ylabel("累计达标概率")
			plt.title(f"组 {grp} 的 KM 累计达标曲线")
			plt.ylim(0, 1)
			plt.grid(alpha=0.3)
			plt.legend()
			png = os.path.join(figdir, f"KM_F_curve_group_{grp}.png")
			plt.tight_layout()
			plt.savefig(png, dpi=150)
			plt.close()
		print(f"图已保存到目录: {figdir}")

	print("完成。")


if __name__ == "__main__":
	main() 