import requests
import json

def greedy_decode(prompt: str, max_tokens: int = 20):
    """
    Ollama로 탐욕 디코딩 실행
    매 단계에서 확률이 가장 높은 토큰만 선택 (temperature=0)
    """
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "options": {
                "temperature": 0,      # ★ 핵심: 0이면 항상 최고 확률 토큰 선택 = 탐욕 알고리즘
                "top_k": 1,            # 후보를 1개로 제한
                "num_predict": max_tokens
            },
            "stream": False
        }
    )
    result = response.json()
    return result["response"]


if __name__ == "__main__":
    prompt = "서울의 봄 날씨는"
    print(f"입력: {prompt}")
    print(f"출력: {greedy_decode(prompt)}")