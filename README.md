# 新闻情感分析系统

基于 Python + Flask + jieba + TF-IDF + 朴素贝叶斯的中文新闻情感二分类系统

## 功能特性

- ✅ **中文分词**：基于 jieba 的精准分词 + 停用词过滤
- ✅ **特征提取**：TF-IDF 向量化文本特征
- ✅ **情感分类**：MultinomialNB 朴素贝叶斯二分类（正面/负面）
- ✅ **数据存储**：SQLite 存储新闻原文与分类结果
- ✅ **可视化**：ECharts 情感占比饼图 + 时序趋势图
- ✅ **批量处理**：支持单条预测、批量预测、CSV导入
- ✅ **历史回溯**：支持按情感、日期、关键词筛选历史数据
- ✅ **模型解释**：展示正负关键词，可解释性强

## 安装与运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 SECRET_KEY（推荐）

复制 `.env.example` 为 `.env` 并修改配置：

```bash
# Windows
copy .env.example .env

# Linux/Mac
cp .env.example .env
```

生成安全密钥并填入 `.env`：

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

示例 `.env`：
```
SECRET_KEY=a1b2c3d4e5f6...（你的随机密钥）
```

> ⚠️ 安全提示：如果不配置 `.env`，系统会自动生成临时密钥，但每次重启服务会变化，可能导致会话失效。

### 3. 启动服务

```bash
python app.py
```

启动后访问：**http://localhost:5000**

## 项目结构

```
qinggan/
├── app.py              # Flask 主应用
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量示例
├── .gitignore
├── data/
│   └── stopwords.txt   # 中文停用词表
│   └── train_data.csv  # 训练数据（运行时生成）
├── templates/
│   └── index.html      # 前端页面
├── models/             # 训练模型（运行时生成）
└── sentiment.db        # SQLite 数据库（运行时生成）
```

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/predict` | POST | 单条情感预测 |
| `/api/batch_predict` | POST | 批量情感预测 |
| `/api/import_csv` | POST | 上传CSV文件 |
| `/api/news` | GET | 历史新闻列表（分页+筛选） |
| `/api/news/<id>` | GET | 单条新闻详情 |
| `/api/statistics` | GET | 统计数据（图表用） |
| `/api/model_info` | GET | 模型信息 |
| `/api/retrain` | POST | 重新训练模型 |

## 自定义训练数据

在 `data/train_data.csv` 中添加训练数据：

```csv
text,label
公司业绩大幅增长，营收创新高,1
公司业绩大幅下滑，亏损严重,0
新产品发布，市场反响热烈,1
股价暴跌，投资者损失惨重,0
```

- `label=1`：正面情感
- `label=0`：负面情感

添加后可在页面点击「重新训练模型」或重启服务。

## 技术栈

| 模块 | 技术 |
|------|------|
| Web框架 | Flask |
| 中文分词 | jieba |
| 特征提取 | TF-IDF (sklearn) |
| 分类模型 | MultinomialNB 朴素贝叶斯 |
| 数据存储 | SQLite |
| 前端图表 | ECharts |

## 课设演示优势

1. **训练速度快**：朴素贝叶斯计算简单，无需GPU
2. **可解释性强**：可查看关键词权重，便于展示
3. **资源消耗低**：普通电脑即可流畅运行
4. **可视化完善**：饼图、时序图、仪表盘齐全
5. **界面友好**：支持中文，操作直观

## 安全说明

- SECRET_KEY 从环境变量或 `.env` 文件读取
- 每次启动自动生成随机临时密钥（未配置时）
- `.env` 文件已加入 `.gitignore`，不会泄露
