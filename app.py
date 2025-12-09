import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
import os
import time
from openai import OpenAI
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# ★★★ 配置与环境初始化 ★★★
# ==========================================
st.set_page_config(page_title="DeepSeek A股智能分析师", layout="wide")

# --- 安全清除代理设置 ---
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
os.environ['NO_PROXY'] = '*'

# --- 侧边栏配置 ---
with st.sidebar:
    st.header("⚙️ 系统设置")
    DEEPSEEK_API_KEY = st.text_input("DeepSeek API Key", value="sk-9fa7a4771f0f45ad8cb11d96c6af42ae", type="password")
    BASE_URL = "https://api.deepseek.com"
    st.info("数据源：新浪财经 (Sina)\nAI模型：DeepSeek-V3")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=BASE_URL)

# ==========================================
# ★★★ 核心逻辑函数 (保持不变) ★★★
# ==========================================

def tdx_sma(series, n, m=1):
    """通达信 SMA 算法"""
    results = []
    y_prev = 0
    if len(series) > 0: y_prev = series.iloc[0]
    for x in series:
        y = (m * x + (n - m) * y_prev) / n
        results.append(y)
        y_prev = y
    return pd.Series(results, index=series.index)

def add_sina_prefix(code):
    """新浪接口专用前缀处理"""
    code = str(code).strip()
    if code.startswith(('sh', 'sz', 'bj')): return code 
    if code.startswith('6'): return f"sh{code}"
    elif code.startswith(('0', '3')): return f"sz{code}"
    elif code.startswith(('4', '8')): return f"bj{code}"
    else: return code

# --- 数据获取与计算模块 ---

@st.cache_data(ttl=3600)
def get_stock_list_cached():
    """获取全市场股票列表 (代码, 名称)"""
    try:
        df = ak.stock_info_a_code_name()
        mask = df['name'].apply(lambda x: 'ST' not in x and '退' not in x)
        clean_df = df[mask]
        return clean_df
    except Exception as e:
        return pd.DataFrame()

def get_stock_name_by_code(code, stock_list_df):
    """根据代码查找名称"""
    try:
        # 去除可能的 sh/sz 前缀进行匹配
        pure_code = code.lower().replace('sh', '').replace('sz', '').replace('bj', '')
        row = stock_list_df[stock_list_df['code'] == pure_code]
        if not row.empty:
            return row.iloc[0]['name']
        return "未知股票"
    except:
        return "未知股票"

def get_stock_data(symbol):
    """获取日线数据"""
    try:
        sina_symbol = add_sina_prefix(symbol)
        df = ak.stock_zh_a_daily(symbol=sina_symbol, adjust="qfq")
        if df is None or df.empty: return None
        
        df.rename(columns={
            'date': 'Date', 'open': 'Open', 'high': 'High', 
            'low': 'Low', 'close': 'Close', 'volume': 'Volume'
        }, inplace=True)
        
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        return df
    except Exception:
        return None

def calculate_indicators(df_daily):
    """指标计算"""
    if df_daily is None or len(df_daily) < 40: return None
    try:
        df = df_daily.copy()
        low = df['Low']; high = df['High']; close = df['Close']; open_ = df['Open']
        
        # 指标 1: 主力进场 (VAR5)
        avg_price = (low + open_ + close + high) / 4
        var1 = avg_price.shift(1)
        abs_diff = (low - var1).abs()
        max_diff = (low - var1).clip(lower=0)
        sma_max = tdx_sma(max_diff, 10, 1).replace(0, 0.0001)
        var2 = tdx_sma(abs_diff, 13, 1) / sma_max
        var3 = var2.ewm(span=10, adjust=False).mean()
        var4 = low.rolling(window=33).min()
        condition = np.where(low <= var4, var3, 0)
        var5 = pd.Series(condition, index=df.index).ewm(span=3, adjust=False).mean()
        df['Ind1_VAR5'] = var5

        # 指标 2: 资金流 (MainStreamFund)
        llv_34 = low.rolling(34).min()
        hhv_34 = high.rolling(34).max()
        denom = (hhv_34 - llv_34).replace(0, 0.0001)
        df['MainStreamFund'] = (100 * (close - llv_34) / denom).ewm(span=3, adjust=False).mean()

        return df
    except Exception:
        return None

def get_ai_analysis(df, code, name):
    """AI 分析 (包含具体的股票名称)"""
    recent_data = df.tail(5)[['Close', 'Volume', 'Ind1_VAR5', 'MainStreamFund']].to_string()
    
    prompt = f"""
    你是一个专业的A股技术分析师。正在分析股票：**{name} (代码: {code})**。
    以下是该股票最近5个交易日的技术指标数据：
    {recent_data}
    
    指标说明：
    1. Ind1_VAR5: 主力吸筹痕迹指标。数值越大，主力在底部吸筹迹象越明显。
    2. MainStreamFund: 资金活跃度指标(0-100)。上穿20通常视为资金启动。
    
    请根据数据：
    1. 明确指出该股票（{name}）的主力资金意图。
    2. 结合价格走势给出简短判断。
    3. 给出明确的操作建议（买入/观望/卖出）。
    请用Markdown格式输出，重点加粗。
    """
    try:
        res = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0.3
        )
        return res.choices[0].message.content.strip()
    except Exception as e:
        return f"AI 连接失败: {str(e)}"

# ==========================================
# ★★★ 前端界面逻辑 ★★★
# ==========================================

st.title("📈 DeepSeek A股智能决策系统")
st.caption("基于新浪财经数据源 | 融合主力吸筹算法 | 实时扫描")

# 获取全量列表（用于查找名称和扫描）
all_stock_list_df = get_stock_list_cached()

tab1, tab2 = st.tabs(["🔍 个股深度分析", "🚀 实时批量扫雷"])

# --- TAB 1: 个股分析 ---
with tab1:
    col1, col2 = st.columns([1, 3])
    with col1:
        st.subheader("输入股票")
        # 用户只需输入代码
        stock_input = st.text_input("股票代码 (如 600519)", value="600519")
        
        # 自动匹配名称逻辑
        detected_name = "未知"
        if stock_input and not all_stock_list_df.empty:
            detected_name = get_stock_name_by_code(stock_input, all_stock_list_df)
            st.info(f"识别为: **{detected_name}**")
            
        run_btn = st.button("开始分析", type="primary", use_container_width=True)

    with col2:
        if run_btn and stock_input:
            with st.spinner(f'正在获取 {detected_name} ({stock_input}) 数据...'):
                df_raw = get_stock_data(stock_input)
                
                if df_raw is not None:
                    df_calc = calculate_indicators(df_raw)
                    
                    if df_calc is not None:
                        last_close = df_calc.iloc[-1]['Close']
                        last_fund = df_calc.iloc[-1]['MainStreamFund']
                        last_var5 = df_calc.iloc[-1]['Ind1_VAR5']
                        
                        kpi1, kpi2, kpi3 = st.columns(3)
                        kpi1.metric("最新收盘价", f"¥{last_close:.2f}")
                        kpi2.metric("主力吸筹值 (VAR5)", f"{last_var5:.2f}", delta_color="inverse")
                        kpi3.metric("资金活跃度", f"{last_fund:.2f}", delta=f"{last_fund - df_calc.iloc[-2]['MainStreamFund']:.2f}")

                        st.divider()

                        # 图表
                        fig = make_subplots(specs=[[{"secondary_y": True}]])
                        fig.add_trace(go.Scatter(x=df_calc.index, y=df_calc['Close'], name="股价", line=dict(color='gray', width=1)), secondary_y=False)
                        fig.add_trace(go.Scatter(x=df_calc.index, y=df_calc['MainStreamFund'], name="资金线", line=dict(color='red', width=2)), secondary_y=True)
                        fig.add_trace(go.Bar(x=df_calc.index, y=df_calc['Ind1_VAR5'], name="主力吸筹", marker_color='orange', opacity=0.5), secondary_y=True)
                        fig.update_layout(title=f"{detected_name} ({stock_input}) 趋势分析", height=400, hovermode="x unified")
                        st.plotly_chart(fig, use_container_width=True)

                        # AI 分析 (传入名称)
                        st.subheader(f"🤖 DeepSeek 对 {detected_name} 的建议")
                        ai_placeholder = st.empty()
                        ai_placeholder.info("AI 正在思考中...")
                        analysis_text = get_ai_analysis(df_calc, stock_input, detected_name)
                        ai_placeholder.markdown(analysis_text)
                    else:
                        st.error("数据不足，无法计算指标。")
                else:
                    st.error("无法获取数据，请检查股票代码。")

# --- TAB 2: 批量扫描 (升级版) ---
with tab2:
    st.warning("批量扫描速度受网络限制。发现结果将实时显示在下方表格中。")
    
    # 1. 数量限制调整到 5200
    scan_limit = st.slider("扫描范围 (按顺序扫描前 N 只)", 10, 5200, 100)
    
    col_btn, col_export = st.columns([1, 4])
    with col_btn:
        start_scan = st.button("开始全市场扫描", type="primary")

    # 2. 占位符：用于实时渲染表格
    results_placeholder = st.empty()
    export_placeholder = st.empty() # 用于放置下载按钮
    
    if start_scan:
        if all_stock_list_df.empty:
            st.error("无法获取股票列表")
        else:
            stocks = list(zip(all_stock_list_df['code'], all_stock_list_df['name']))[:scan_limit]
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            found_stocks = [] # 用于存储实时发现的股票
            
            for i, (code, name) in enumerate(stocks):
                status_text.text(f"正在分析 ({i+1}/{len(stocks)}): {code} {name} ...")
                progress_bar.progress((i + 1) / len(stocks))
                
                df = get_stock_data(code)
                if df is None: continue
                
                df_calc = calculate_indicators(df)
                if df_calc is None: continue
                
                curr = df_calc.iloc[-1]
                prev = df_calc.iloc[-2]
                reasons = []
                
                # 选股逻辑
                if (prev['Ind1_VAR5'] > 0.5) and (curr['Ind1_VAR5'] < prev['Ind1_VAR5']):
                    reasons.append("主力洗盘结束")
                if (prev['MainStreamFund'] <= 20 and curr['MainStreamFund'] > 20):
                    reasons.append("资金启动")
                
                if reasons:
                    # 发现目标，加入列表
                    found_stocks.append({
                        "代码": code,
                        "名称": name,
                        "现价": round(curr['Close'], 2),
                        "理由": " | ".join(reasons),
                        "发现时间": time.strftime("%H:%M:%S")
                    })
                    
                    # ★★★ 核心修改：实时更新表格 ★★★
                    # 每发现一个，就立即刷新 DataFrame 显示
                    realtime_df = pd.DataFrame(found_stocks)
                    results_placeholder.dataframe(realtime_df, use_container_width=True)

            progress_bar.empty()
            status_text.success(f"扫描完成！共发现 {len(found_stocks)} 只标的。")
            
            # 3. 导出 CSV 功能
            if found_stocks:
                final_df = pd.DataFrame(found_stocks)
                csv = final_df.to_csv(index=False).encode('utf-8-sig')
                
                export_placeholder.download_button(
                    label="📥 一键导出结果为 CSV",
                    data=csv,
                    file_name=f"stock_scan_result_{time.strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    type="secondary"
                )
            else:
                st.info("本次扫描未发现符合条件的股票。")