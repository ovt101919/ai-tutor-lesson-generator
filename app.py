import os
import json
import time
import urllib.parse
import requests
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)

gemini_api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=gemini_api_key)
youtube_api_key = os.getenv("YOUTUBE_API_KEY")

# 優先使用回應速度最快的輕量版模型，遇高負載自動切換備援
MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]


def call_gemini_fast(contents, is_json=True):
    """快速呼叫模型，失敗立即切換備援不空等"""
    last_error = None
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if is_json else "text/plain",
        temperature=0.6,
    )
    for model_name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return response.text, model_name
        except Exception as e:
            last_error = e
            print(f"[模型切換] {model_name} 略過: {e}")
    raise last_error


def fetch_reference_image(search_query):
    """從 Wikimedia Commons 快速檢索教學參考圖（限時 3 秒內完成）"""
    if not search_query:
        return None, None
    url = "https://commons.wikimedia.org/w/api.php"
    headers = {"User-Agent": "TutorLessonGenerator/1.0 (Educational Project)"}
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {search_query}",
        "gsrnamespace": 6,
        "gsrlimit": 3,
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
        "iiurlwidth": 600,
        "format": "json",
    }
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=3).json()
        pages = resp.get("query", {}).get("pages", {})
        for page in pages.values():
            info = page.get("imageinfo", [{}])[0]
            thumb_url = info.get("thumburl") or info.get("url")
            mime = info.get("mime", "image/jpeg")
            if thumb_url and mime in ["image/jpeg", "image/png"]:
                title = page.get("title", "").replace("File:", "")
                return thumb_url, title
    except Exception as e:
        print(f"[參考圖檢索超時略過] {e}")
    return None, None


def search_youtube_videos(query):
    # 1. 若有設定官方 YouTube Data API v3 Key，優先使用
    if youtube_api_key:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": 3,
            "relevanceLanguage": "zh-Hant",
            "safeSearch": "strict",
            "key": youtube_api_key,
        }
        try:
            resp = requests.get(url, params=params, timeout=4).json()
            videos = []
            for item in resp.get("items", []):
                videos.append({
                    "title": item["snippet"]["title"],
                    "channel": item["snippet"]["channelTitle"],
                    "video_id": item["id"]["videoId"],
                })
            if videos:
                return {"mode": "api", "videos": videos, "search_query": query}
        except Exception as e:
            print(f"[YouTube API 錯誤] {e}")

    # 2. 免 API Key 自動檢索前 3 支教學影片並嵌入播放
    try:
        from ytscrape import YouTube
        videos = []
        with YouTube() as yt:
            for v in yt.search(query, max_results=3):
                if getattr(v, "video_id", None):
                    videos.append({
                        "title": getattr(v, "title", "相關教學影片"),
                        "channel": getattr(v, "channel_name", "YouTube 教學頻道"),
                        "video_id": v.video_id,
                    })
        if videos:
            return {"mode": "api", "videos": videos, "search_query": query}
    except Exception as e:
        print(f"[免Key影片檢索略過] {e}")

    # 3. 最終安全備案：提供搜尋連結
    encoded_q = urllib.parse.quote(query)
    return {
        "mode": "fallback",
        "search_query": query,
        "search_url": f"https://www.youtube.com/results?search_query={encoded_q}",
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def generate_lesson():
    start_time = time.time()
    data = request.json
    school = data.get("school", "").strip()
    grade = data.get("grade", "國小五年級")
    subject = data.get("subject", "社會")
    version = data.get("version", "翰林版")
    topic = data.get("topic", "").strip()

    if not topic:
        return jsonify({"error": "請輸入單元主題！"}), 400

    prompt = f"""
你是一位台灣資深且擅長視覺化教學的專業家教老師。請根據以下學生背景與進度製作客製化教案：
- 學校：{school if school else "未指定"}
- 年級：{grade}
- 科目：{subject}
- 教科書版本：{version}
- 單元主題：{topic}

請務必輸出純 JSON 格式，包含以下 9 個欄位（所有欄位皆不可省略）：
1. "version_note": 說明地區常見教科書版本提示，並以 {version} 為主軸。
2. "lesson_title": 吸引該年齡層的單元標題。
3. "teaching_tip": 給家教老師的 1 段破冰提問或教學引導建議。
4. "key_concepts": 陣列，包含 3 個核心知識點，每個物件有 "point" (重點標題) 與 "explanation" (適合{grade}的白話解說)。
5. "quiz": 陣列，包含 5 題由淺入深的單選題，每題有 "question"、"options" (4個選項)、"answer" (如 "A")、"explanation" (解析)。
6. "wiki_image_query": 用 2-3 個「英文關鍵字」搜尋維基百科教學參考圖（例如："sunny beach sand ocean" 或 "Fort Zeelandia Taiwan"）。
7. "final_image_prompt": 針對本單元生活應用場景，寫出 35-45 字的「英文」插畫 Prompt。規則：(1) 嚴禁出現 diagram、chart、arrows、beakers、comparison 等抽象圖表詞彙；(2) 改為描繪一個生動具體的生活或歷史場景（例如：陽光照耀下的金色沙灘與藍色海浪、或荷蘭帆船停靠在熱蘭遮城港口）；(3) 風格統一為 "Warm flat vector editorial illustration, vibrant colors, clean composition, studio ghibli inspired scenery, no text, no watermark"。
8. "image_caption": 這張核心教學圖卡的中文重點圖說（20字以內）。
9. "youtube_query": 搜尋本單元台灣教學影片的中文關鍵字。
"""

    try:
        raw_text, used_model = call_gemini_fast(prompt, is_json=True)
        result = json.loads(raw_text)

        # 快速檢索網路教學參考圖
        ref_url, ref_title = fetch_reference_image(result.get("wiki_image_query", ""))
        if ref_url:
            vision_analysis = f"已自動檢索網路教學參考圖（檔案：{ref_title}），並結合生活情境插畫風格生成教學圖卡！"
        else:
            vision_analysis = "已依據單元生活應用場景建立視覺構圖並生成主題教學插畫。"

        # 防呆安全取值：確保即使模型偶爾漏掉欄位也不會發生 KeyError
        img_prompt = (
            result.get("final_image_prompt")
            or result.get("image_prompt")
            or f"Warm flat vector editorial illustration representing {topic}, vibrant colors, clean composition, no text, no watermark"
        )
        result["final_image_prompt"] = img_prompt

        seed = int(time.time()) % 10000
        encoded_prompt = urllib.parse.quote(img_prompt)
        generated_img_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=640&height=384&model=flux&seed={seed}&nologo=true"

        result["reference_image_url"] = ref_url
        result["generated_image_url"] = generated_img_url
        result["vision_analysis"] = vision_analysis
        result["used_model"] = used_model
        result.setdefault("image_caption", f"{topic}－主題情境教學圖卡")

        elapsed = round(time.time() - start_time, 2)
        print("=" * 55)
        print(f"[生成成功] 耗時：{elapsed} 秒 | Model: {used_model}")
        print(f"[單元] {grade} {subject} - {topic} ({version})")
        print(f"[生圖 Prompt] {img_prompt}")
        print("=" * 55)

        result["youtube_data"] = search_youtube_videos(result.get("youtube_query", f"{grade} {subject} {topic}"))
        return jsonify(result)

    except Exception as e:
        print(f"[系統錯誤] {str(e)}")
        return jsonify({"error": f"生成失敗：{str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)