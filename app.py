import os
import secrets
import jieba
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, g
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import re

def get_secret_key():
    env_key = os.environ.get('SECRET_KEY')
    if env_key:
        return env_key
    
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    if key.strip() == 'SECRET_KEY':
                        return value.strip().strip('"\'')
    
    generated_key = secrets.token_hex(32)
    print(f"\n[警告] 未找到 SECRET_KEY，已自动生成临时密钥")
    print(f"[提示] 建议在 .env 文件中设置 SECRET_KEY={generated_key}")
    return generated_key

app = Flask(__name__)
app.config['SECRET_KEY'] = get_secret_key()
app.config['DATABASE'] = os.path.join(os.path.dirname(__file__), 'sentiment.db')
app.config['MODEL_PATH'] = os.path.join(os.path.dirname(__file__), 'models', 'sentiment_model.pkl')
app.config['STOPWORDS_PATH'] = os.path.join(os.path.dirname(__file__), 'data', 'stopwords.txt')

stop_words = set()
model = None
vectorizer = None

def init_stopwords():
    global stop_words
    if os.path.exists(app.config['STOPWORDS_PATH']):
        with open(app.config['STOPWORDS_PATH'], 'r', encoding='utf-8') as f:
            stop_words = set(line.strip() for line in f if line.strip())
    else:
        default_stopwords = [
            '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这', '那', '他', '她', '它', '们', '这个', '那个', '什么', '怎么',
            '为什么', '哪', '哪里', '谁', '多少', '几', '啊', '吧', '呢', '吗', '呀',
            '哦', '嗯', '哈', '哎', '唉', '喂', '嗨', '啦', '喽', '罢了', '而已', '嘛',
            '被', '把', '让', '给', '跟', '和', '与', '或', '或者', '以及', '及其',
            '如果', '假如', '即使', '虽然', '但是', '然而', '不过', '可是', '因此',
            '所以', '于是', '然后', '后来', '最后', '终于', '已经', '正在', '将要',
            '曾经', '仍然', '还是', '已经', '正在', '将要', '曾经', '仍然', '还是',
            '之', '其', '以', '于', '而', '且', '与', '或', '及', '等', '等等', '些',
            '每', '各', '某', '另', '该', '本', '此', '这样', '那样', '如此', '这般'
        ]
        stop_words = set(default_stopwords)

def clean_text(text):
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', str(text))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(text):
    text = clean_text(text)
    words = jieba.lcut(text)
    words = [w for w in words if w not in stop_words and len(w) > 1]
    return ' '.join(words)

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(app.config['DATABASE'])
        db.row_factory = sqlite3.Row
    return db

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    os.makedirs(os.path.dirname(app.config['DATABASE']), exist_ok=True)
    with app.app_context():
        db = get_db()
        cursor = db.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS news (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT,
                source TEXT,
                publish_date DATE,
                sentiment INTEGER,
                confidence REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_sentiment ON news(sentiment)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_publish_date ON news(publish_date)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_created_at ON news(created_at)')
        db.commit()

def init_model():
    global model, vectorizer
    
    os.makedirs(os.path.dirname(app.config['MODEL_PATH']), exist_ok=True)
    
    if os.path.exists(app.config['MODEL_PATH']):
        try:
            model_data = joblib.load(app.config['MODEL_PATH'])
            model = model_data['model']
            vectorizer = model_data['vectorizer']
            print("Model loaded successfully!")
            return
        except Exception as e:
            print(f"Error loading model: {e}")
    
    train_model()

def train_model():
    global model, vectorizer
    
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'train_data.csv')
    
    if not os.path.exists(data_path):
        sample_data = generate_sample_data()
        df = pd.DataFrame(sample_data)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False, encoding='utf-8-sig')
        print("Sample training data generated.")
    else:
        df = pd.read_csv(data_path, encoding='utf-8-sig')
    
    print("Preprocessing text data...")
    df['processed'] = df['text'].apply(tokenize)
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    
    model = MultinomialNB(alpha=0.1)
    
    X_train_vec = vectorizer.fit_transform(X_train)
    model.fit(X_train_vec, y_train)
    
    X_test_vec = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_vec)
    
    print("\nModel Training Report:")
    print(classification_report(y_test, y_pred, target_names=['负面', '正面']))
    
    model_data = {
        'model': model,
        'vectorizer': vectorizer
    }
    joblib.dump(model_data, app.config['MODEL_PATH'])
    print(f"\nModel saved to: {app.config['MODEL_PATH']}")

def generate_sample_data():
    positive_texts = [
        "公司业绩大幅增长，营收创新高",
        "新产品发布，市场反响热烈",
        "政府出台利好政策，行业迎来发展机遇",
        "公司获得重大订单，前景看好",
        "技术突破，产品竞争力显著提升",
        "管理层换届，新任领导备受期待",
        "股价连续上涨，投资者信心增强",
        "合作协议签署，拓展新市场",
        "产品质量提升，客户满意度高",
        "人才战略实施，团队实力增强",
        "市场份额扩大，行业地位提升",
        "财务状况改善，负债大幅减少",
        "研发投入增加，创新能力提升",
        "品牌价值提升，知名度提高",
        "供应链优化，成本显著降低",
        "用户增长迅速，活跃度持续攀升",
        "竞争对手退出，市场空间扩大",
        "政策红利释放，业绩大幅提升",
        "股权激励计划实施，员工积极性高涨",
        "战略转型成功，业务结构优化",
        "产品获得奖项，行业认可度提高",
        "渠道拓展顺利，销售网络完善",
        "现金流充足，抗风险能力增强",
        "客户留存率提升，粘性增强",
        "国际化战略推进，海外市场突破",
        "并购重组完成，资源整合优化",
        "数字化转型成功，运营效率提升",
        "绿色发展理念落实，ESG评级提升",
        "投资者关系改善，机构关注度提高"
    ]
    
    negative_texts = [
        "公司业绩大幅下滑，亏损严重",
        "产品质量问题频发，消费者投诉不断",
        "高管离职，公司战略方向不明",
        "股价连续暴跌，投资者损失惨重",
        "财务造假曝光，面临监管处罚",
        "市场竞争加剧，份额大幅萎缩",
        "项目失败，投资损失巨大",
        "法律诉讼缠身，面临巨额赔偿",
        "供应链中断，生产停滞",
        "产品召回，品牌形象受损",
        "债务违约，信用评级下调",
        "内部管理混乱，员工流失严重",
        "技术落后，被竞争对手超越",
        "政策收紧，行业发展受限",
        "环境污染问题，面临整改处罚",
        "客户流失严重，收入大幅减少",
        "投资失败，资金链紧张",
        "产品滞销，库存积压严重",
        "安全事故频发，生产受影响",
        "数据泄露，用户信任危机",
        "并购失败，商誉减值",
        "原材料价格上涨，成本压力增大",
        "汇率波动，汇兑损失严重",
        "合规问题，面临监管调查",
        "产能过剩，开工率不足",
        "消费者需求下滑，市场疲软",
        "关键人才流失，核心能力受损",
        "审计意见异常，年报难产",
        "战略失误，错失发展机遇",
        "关联交易频繁，利益输送嫌疑"
    ]
    
    data = []
    for text in positive_texts:
        data.append({'text': text, 'label': 1})
    for text in negative_texts:
        data.append({'text': text, 'label': 0})
    
    return data

def predict_sentiment(text):
    if model is None or vectorizer is None:
        return {'sentiment': 0, 'confidence': 0.5, 'sentiment_text': '未知'}
    
    processed = tokenize(text)
    vec = vectorizer.transform([processed])
    
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    
    confidence = float(max(probabilities))
    
    sentiment_text = '正面' if prediction == 1 else '负面'
    
    return {
        'sentiment': int(prediction),
        'confidence': round(confidence, 4),
        'sentiment_text': sentiment_text,
        'processed': processed
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        title = data.get('title', '').strip()
        source = data.get('source', '')
        publish_date = data.get('publish_date', None)
        save_to_db = data.get('save', True)
        
        if not text and not title:
            return jsonify({'error': '请输入文本内容或标题'}), 400
        
        full_text = title + ' ' + text if title else text
        
        result = predict_sentiment(full_text)
        
        if save_to_db:
            db = get_db()
            cursor = db.cursor()
            
            if publish_date:
                try:
                    publish_date = datetime.strptime(publish_date, '%Y-%m-%d').date()
                except:
                    publish_date = None
            
            cursor.execute('''
                INSERT INTO news (title, content, source, publish_date, sentiment, confidence)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (title or text[:100], text, source, publish_date, result['sentiment'], result['confidence']))
            db.commit()
            
            result['id'] = cursor.lastrowid
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch_predict', methods=['POST'])
def api_batch_predict():
    try:
        data = request.get_json()
        news_list = data.get('news', [])
        save_to_db = data.get('save', True)
        
        if not news_list:
            return jsonify({'error': '请提供新闻数据'}), 400
        
        results = []
        db = get_db()
        cursor = db.cursor()
        
        for item in news_list:
            title = item.get('title', '').strip()
            content = item.get('content', '').strip()
            source = item.get('source', '')
            publish_date = item.get('publish_date', None)
            
            if not title and not content:
                continue
            
            full_text = title + ' ' + content if title else content
            result = predict_sentiment(full_text)
            
            if save_to_db:
                if publish_date:
                    try:
                        publish_date_obj = datetime.strptime(publish_date, '%Y-%m-%d').date()
                    except:
                        publish_date_obj = None
                else:
                    publish_date_obj = None
                
                cursor.execute('''
                    INSERT INTO news (title, content, source, publish_date, sentiment, confidence)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (title or content[:100], content, source, publish_date_obj, 
                      result['sentiment'], result['confidence']))
                
                result['id'] = cursor.lastrowid
            
            result['title'] = title
            results.append(result)
        
        if save_to_db:
            db.commit()
        
        return jsonify({
            'total': len(results),
            'positive_count': sum(1 for r in results if r['sentiment'] == 1),
            'negative_count': sum(1 for r in results if r['sentiment'] == 0),
            'results': results
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/import_csv', methods=['POST'])
def api_import_csv():
    try:
        if 'file' not in request.files:
            return jsonify({'error': '请上传文件'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '请选择文件'}), 400
        
        df = pd.read_csv(file, encoding='utf-8-sig')
        
        required_cols = ['title', 'content']
        if not all(col in df.columns for col in required_cols):
            return jsonify({'error': 'CSV文件必须包含 title 和 content 列'}), 400
        
        news_list = []
        for _, row in df.iterrows():
            item = {
                'title': str(row.get('title', '')) if pd.notna(row.get('title')) else '',
                'content': str(row.get('content', '')) if pd.notna(row.get('content')) else '',
                'source': str(row.get('source', '')) if pd.notna(row.get('source')) else '',
                'publish_date': str(row.get('publish_date', '')) if pd.notna(row.get('publish_date')) else None
            }
            news_list.append(item)
        
        return jsonify({
            'message': f'成功读取 {len(news_list)} 条新闻',
            'news_list': news_list
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/news', methods=['GET'])
def api_news():
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        sentiment = request.args.get('sentiment', None)
        start_date = request.args.get('start_date', None)
        end_date = request.args.get('end_date', None)
        keyword = request.args.get('keyword', None)
        
        db = get_db()
        cursor = db.cursor()
        
        conditions = ['1=1']
        params = []
        
        if sentiment is not None:
            conditions.append('sentiment = ?')
            params.append(int(sentiment))
        
        if start_date:
            conditions.append('date(created_at) >= ?')
            params.append(start_date)
        
        if end_date:
            conditions.append('date(created_at) <= ?')
            params.append(end_date)
        
        if keyword:
            conditions.append('(title LIKE ? OR content LIKE ?)')
            keyword_param = f'%{keyword}%'
            params.extend([keyword_param, keyword_param])
        
        where_clause = ' AND '.join(conditions)
        
        count_query = f'SELECT COUNT(*) as total FROM news WHERE {where_clause}'
        cursor.execute(count_query, params)
        total = cursor.fetchone()['total']
        
        offset = (page - 1) * per_page
        query = f'''
            SELECT id, title, content, source, publish_date, sentiment, confidence, created_at
            FROM news 
            WHERE {where_clause}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        '''
        cursor.execute(query, params + [per_page, offset])
        rows = cursor.fetchall()
        
        news_list = []
        for row in rows:
            news_list.append({
                'id': row['id'],
                'title': row['title'],
                'content': row['content'][:200] + '...' if len(row['content']) > 200 else row['content'],
                'source': row['source'],
                'publish_date': row['publish_date'],
                'sentiment': row['sentiment'],
                'sentiment_text': '正面' if row['sentiment'] == 1 else '负面',
                'confidence': row['confidence'],
                'created_at': row['created_at']
            })
        
        return jsonify({
            'total': total,
            'page': page,
            'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page,
            'data': news_list
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/news/<int:news_id>', methods=['GET'])
def api_news_detail(news_id):
    try:
        db = get_db()
        cursor = db.cursor()
        
        cursor.execute('''
            SELECT id, title, content, source, publish_date, sentiment, confidence, created_at
            FROM news 
            WHERE id = ?
        ''', (news_id,))
        
        row = cursor.fetchone()
        
        if not row:
            return jsonify({'error': '新闻不存在'}), 404
        
        full_text = row['title'] + ' ' + row['content']
        processed = tokenize(full_text)
        
        news_data = {
            'id': row['id'],
            'title': row['title'],
            'content': row['content'],
            'source': row['source'],
            'publish_date': row['publish_date'],
            'sentiment': row['sentiment'],
            'sentiment_text': '正面' if row['sentiment'] == 1 else '负面',
            'confidence': row['confidence'],
            'created_at': row['created_at'],
            'processed_text': processed
        }
        
        return jsonify(news_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/statistics', methods=['GET'])
def api_statistics():
    try:
        start_date = request.args.get('start_date', None)
        end_date = request.args.get('end_date', None)
        
        db = get_db()
        cursor = db.cursor()
        
        conditions = ['1=1']
        params = []
        
        if start_date:
            conditions.append('date(created_at) >= ?')
            params.append(start_date)
        
        if end_date:
            conditions.append('date(created_at) <= ?')
            params.append(end_date)
        
        where_clause = ' AND '.join(conditions)
        
        cursor.execute(f'''
            SELECT sentiment, COUNT(*) as count
            FROM news 
            WHERE {where_clause}
            GROUP BY sentiment
        ''', params)
        
        sentiment_counts = {0: 0, 1: 0}
        for row in cursor.fetchall():
            sentiment_counts[row['sentiment']] = row['count']
        
        total = sentiment_counts[0] + sentiment_counts[1]
        
        cursor.execute(f'''
            SELECT date(created_at) as date,
                   SUM(CASE WHEN sentiment = 1 THEN 1 ELSE 0 END) as positive_count,
                   SUM(CASE WHEN sentiment = 0 THEN 1 ELSE 0 END) as negative_count
            FROM news 
            WHERE {where_clause}
            GROUP BY date(created_at)
            ORDER BY date
        ''', params)
        
        timeline_data = []
        for row in cursor.fetchall():
            timeline_data.append({
                'date': row['date'],
                'positive': row['positive_count'],
                'negative': row['negative_count']
            })
        
        cursor.execute(f'''
            SELECT AVG(confidence) as avg_confidence
            FROM news 
            WHERE {where_clause}
        ''', params)
        
        avg_confidence = cursor.fetchone()['avg_confidence'] or 0
        
        recent_sentiments = []
        if timeline_data:
            last_dates = timeline_data[-7:] if len(timeline_data) > 7 else timeline_data
            for d in last_dates:
                total_day = d['positive'] + d['negative']
                if total_day > 0:
                    recent_sentiments.append(d['positive'] / total_day)
        
        recent_trend = sum(recent_sentiments) / len(recent_sentiments) if recent_sentiments else 0.5
        
        return jsonify({
            'total': total,
            'positive': sentiment_counts[1],
            'negative': sentiment_counts[0],
            'positive_rate': sentiment_counts[1] / total if total > 0 else 0,
            'negative_rate': sentiment_counts[0] / total if total > 0 else 0,
            'avg_confidence': round(avg_confidence, 4),
            'recent_trend': round(recent_trend, 4),
            'timeline': timeline_data,
            'pie_data': [
                {'name': '正面', 'value': sentiment_counts[1]},
                {'name': '负面', 'value': sentiment_counts[0]}
            ]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_info', methods=['GET'])
def api_model_info():
    try:
        if model is None or vectorizer is None:
            return jsonify({'error': '模型未加载'}), 500
        
        feature_names = vectorizer.get_feature_names_out()
        feature_count = len(feature_names)
        
        log_prob = model.feature_log_prob_
        
        positive_features = []
        negative_features = []
        
        if hasattr(model, 'classes_'):
            pos_idx = list(model.classes_).index(1)
            neg_idx = list(model.classes_).index(0)
            
            pos_probs = np.exp(log_prob[pos_idx])
            neg_probs = np.exp(log_prob[neg_idx])
            
            pos_top_indices = pos_probs.argsort()[-20:][::-1]
            neg_top_indices = neg_probs.argsort()[-20:][::-1]
            
            for i in pos_top_indices:
                positive_features.append({
                    'word': feature_names[i],
                    'probability': float(pos_probs[i])
                })
            
            for i in neg_top_indices:
                negative_features.append({
                    'word': feature_names[i],
                    'probability': float(neg_probs[i])
                })
        
        return jsonify({
            'model_type': 'Multinomial Naive Bayes',
            'vectorizer_type': 'TF-IDF',
            'feature_count': feature_count,
            'alpha': model.alpha,
            'positive_keywords': positive_features,
            'negative_keywords': negative_features
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/retrain', methods=['POST'])
def api_retrain():
    try:
        train_model()
        return jsonify({'message': '模型重新训练完成'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("新闻情感分析系统启动中...")
    print("=" * 60)
    
    print("\n[1/4] 初始化停用词表...")
    init_stopwords()
    print(f"    已加载 {len(stop_words)} 个停用词")
    
    print("\n[2/4] 初始化数据库...")
    init_db()
    print("    数据库初始化完成")
    
    print("\n[3/4] 加载/训练情感分析模型...")
    init_model()
    
    print("\n[4/4] 启动Flask服务...")
    print("    服务地址: http://localhost:5000")
    print("    按 Ctrl+C 停止服务")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
