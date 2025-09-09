import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from flask import Flask, request, render_template, redirect, url_for, session
import os

app = Flask(__name__)
app.secret_key = "your_secret_key"

# # -----------------------------
# # 画像パス自動判定
# # -----------------------------
IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp"]


def find_image_path(hardware, title):
    for ext in IMAGE_EXTENSIONS:
        path = f"static/images/{hardware}/{title}.{ext}"
        if os.path.exists(path):
            return f"{hardware}/{title}.{ext}"  # static/images 以下の相対パス
    # なければデフォルト画像
    return "default.png"


# # -----------------------------
# # ユーザー入力
# # -----------------------------
# def get_user_input():
#     print("\nリコメンドシステムへようこそ!以下の項目を入力してください。\n")

#     hardware = (
#         input("好みのハードウェアを入力してください（PC, Switch, PS4, PS5): ")
#         .strip()
#         .lower()
#     )

#     genre_input = (
#         input(
#             "好みのジャンルをカンマ区切りで入力してください（例: RPG, アクション, シミュレーション）: "
#         )
#         .lower()
#         .split(",")
#     )
#     genre_input = [g.strip() for g in genre_input]

#     # 各項目を1～5で入力
#     def input_float(prompt):
#         while True:
#             val = float(input(prompt))
#             if 1 <= val <= 5:
#                 return val
#             print("1～5の範囲で入力してください。")

#     contents = input_float("コンテンツの量を1～5で入力してください: ")
#     freedom = input_float("自由度を1～5で入力してください: ")
#     sociality = input_float("社会性を1～5で入力してください: ")
#     BGM = input_float("BGMの強さを1～5で入力してください: ")
#     graphics = input_float("グラフィックの強さを1～5で入力してください: ")
#     empathy = input_float("感情移入の強さを1～5で入力してください: ")
#     threshold = input_float("敷居の低さを1～5で入力してください: ")

#     user_input_list = [contents, freedom, sociality, BGM, graphics, empathy, threshold]

#     return hardware, genre_input, user_input_list


# -----------------------------
# CSV読み込みと前処理
# -----------------------------
def load_and_filter_data(hardware, genre_input):
    # ハードウェアに対応するCSV
    hardware_files = {
        "pc": "PC.csv",
        "switch": "Switch.csv",
        "ps4": "PS4.csv",
        "ps5": "PS5.csv",
    }

    if hardware not in hardware_files:
        raise ValueError(
            "対応していないハードウェアです。PC, Switch, PS4, PS5 のいずれかを入力してください。"
        )

    df = pd.read_csv(hardware_files[hardware])

    # ジャンル統合（元のコードを反映）
    df["genre"] = df["genre"].replace(
        [
            "アクションRPG",
            "ベーシックRPG",
            "その他RPG",
            "シミュレーションRPG",
            "パズルRPG",
            "オンラインRPG",
            "RPG",
        ],
        "RPG",
    )
    df["genre"] = df["genre"].replace(
        ["ランアクション", "格闘ゲーム", "MOBA"], "アクション"
    )
    df["genre"] = df["genre"].replace(
        [
            "ストラテジー",
            "経営・育成シミュレーション",
            "恋愛シミュレーション",
            "その他シミュレーション",
        ],
        "シミュレーション",
    )
    df["genre"] = df["genre"].replace(
        ["野球", "サッカー", "レース", "テニス", "その他スポーツ"], "スポーツ"
    )
    df["genre"] = df["genre"].replace(
        [
            "トレーディングカードゲーム",
            "カードアクション",
            "カードRPG",
            "その他カードゲーム",
        ],
        "カードゲーム",
    )

    df = df.fillna(0)

    # ジャンルフィルタ
    df = df[df["genre"].str.lower().isin(genre_input)]

    if len(df) == 0:
        raise ValueError("指定ジャンルに一致するデータがありません。")

    return df


# -----------------------------
# クラスタリング
# -----------------------------
def cluster_data(df):
    X = df.loc[:, "コンテンツ量":]
    inertia = []
    K = range(1, 11)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        inertia.append(kmeans.inertia_)

    # 自動的に最適kを選択（2次差分法）
    diff2 = np.diff(np.diff(inertia))
    optimal_k = np.argmin(diff2) + 2
    print(f"推定された最適クラスタ数: {optimal_k}")

    # KMeans実行
    kmeans = KMeans(n_clusters=optimal_k, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X)

    return df, kmeans


# -----------------------------
# リコメンド関数
# -----------------------------
def recommend(input_data, df, feature_columns, kmeans):
    cluster_label = kmeans.predict([input_data])[0]
    print(f"\n入力データはクラスタ {cluster_label} に属しています。\n")

    similar_items = df[df["Cluster"] == cluster_label].copy()
    similarity = cosine_similarity([input_data], similar_items[feature_columns])
    similar_items["Similarity"] = similarity[0]
    recommendations = similar_items.sort_values(by="Similarity", ascending=False)
    return recommendations


# -----------------------------
# Flaskルート
# -----------------------------
# @app.route("/", methods=["GET", "POST"])
# def index():
#     if request.method == "POST":
#         hardware = request.form.get("hardware", "").strip().lower()
#         genre_raw = request.form.get("genre", "")
#         genre_input = [g.strip().lower() for g in genre_raw.split(",") if g.strip()]
#         session["recommendations"] = (
#             recommendations[["title", "caption"]].head(5).to_html(index=False)
#         )
#         return redirect(url_for("result"))
#         if not hardware or not genre_input:
#             return render_template(
#                 "index.html", error="ハードウェアとジャンルを入力してください。"
#             )

#     try:
#         user_input_list = [
#             float(request.form.get("contents", 0)),
#             float(request.form.get("freedom", 0)),
#             float(request.form.get("sociality", 0)),
#             float(request.form.get("BGM", 0)),
#             float(request.form.get("graphics", 0)),
#             float(request.form.get("empathy", 0)),
#             float(request.form.get("threshold", 0)),
#         ]

#         # user_input_list = [
#         #     float(request.form["contents"]),
#         #     float(request.form["freedom"]),
#         #     float(request.form["sociality"]),
#         #     float(request.form["BGM"]),
#         #     float(request.form["graphics"]),
#         #     float(request.form["empathy"]),
#         #     float(request.form["threshold"]),
#         # ]

#         df = load_and_filter_data(hardware, genre_input)
#         df, kmeans = cluster_data(df)
#         feature_columns = df.select_dtypes(include=[np.number]).columns[-8:-1]
#         recommendations = recommend(user_input_list, df, feature_columns, kmeans)

#         # 上位5件をHTMLに変換
#         top5 = recommendations[["title", "caption"]].head(5).to_html(index=False)
#         return render_template("result.html", recommendations=top5)

#     except Exception as e:
#         return render_template("index.html", error=str(e))

#     # GET時は入力フォームを表示
#     return render_template("index.html")


@app.route("/", methods=["GET", "POST"])
def index():

    all_genres = ["RPG", "アクション", "シミュレーション", "スポーツ", "カードゲーム"]

    if request.method == "POST":
        hardware = request.form.get("hardware", "").strip().lower()
        genre_raw = request.form.get("genre", "")
        genre_input = [
            g.strip().lower() for g in request.form.getlist("genre") if g.strip()
        ]

        if not hardware or not genre_input:
            return render_template(
                "index.html", error="ハードウェアとジャンルを入力してください。"
            )

        try:
            user_input_list = [
                float(request.form.get("contents", 0)),
                float(request.form.get("freedom", 0)),
                float(request.form.get("sociality", 0)),
                float(request.form.get("BGM", 0)),
                float(request.form.get("graphics", 0)),
                float(request.form.get("empathy", 0)),
                float(request.form.get("threshold", 0)),
            ]

            # データ処理
            df = load_and_filter_data(hardware, genre_input)
            df, kmeans = cluster_data(df)
            feature_columns = df.select_dtypes(include=[np.number]).columns[-8:-1]
            recommendations = recommend(user_input_list, df, feature_columns, kmeans)

            # 上位5件を辞書リストにしてセッションに保存
            top5 = recommendations[["title", "caption", "url"]].head(5)
            cards = []
            for _, row in top5.iterrows():
                cards.append(
                    {
                        "title": row["title"],
                        "caption": row["caption"],
                        "url": row["url"],  # CSVにURLカラムがある場合
                        "image": find_image_path(
                            hardware, row["title"]
                        ),  # static/images/ に保存されている前提
                    }
                )

            session["recommendations"] = cards  # 上位5件のカード情報をセッションに保存

            # 結果ページへリダイレクト
            return redirect(url_for("result"))

        except Exception as e:
            return render_template("index.html", error=str(e))

    # GETリクエスト時は入力フォームを表示
    return render_template("index.html", genres=all_genres, selected_genres=[])


@app.route("/result")
def result():
    recs = session.get("recommendations", [])
    return render_template("result.html", cards=recs)


if __name__ == "__main__":
    app.run(debug=True)

# # -----------------------------
# # 表示関数
# # -----------------------------
# def display_recommendations(recommendations, top_n=5):
#     recommendations_clean = (
#         recommendations[["title", "caption"]].head(top_n).reset_index(drop=True)
#     )
#     recommendations_clean.insert(
#         0, "オススメ順", range(1, len(recommendations_clean) + 1)
#     )
#     print("\nリコメンド結果（上位5件）:")
#     print(recommendations_clean.to_string(index=False))


# # -----------------------------
# # 実行
# # -----------------------------
# hardware, genre_input, user_input = get_user_input()
# df = load_and_filter_data(hardware, genre_input)
# df, kmeans = cluster_data(df)

# feature_columns = df.select_dtypes(include=[np.number]).columns[-8:-1]
# recommendations = recommend(user_input, df, feature_columns, kmeans)
# display_recommendations(recommendations, top_n=5)
