# Face Mask Detection (Streamlit)

這是一個使用 Streamlit 部署的口罩偵測（Face Mask Detection）範例網頁。

**專案檔案**
- `app.py`: Streamlit 應用程式主程式。
- `face_mask_model.pth`: 訓練好的口罩偵測模型（已包含在專案根目錄）。
- `requirements.txt`: Python 相依套件清單。
- `samples/`: 範例影像（可用來測試上傳功能）。

**系統需求**
- Python 3.8 或更新版本
- 建議在虛擬環境（venv/conda）中執行

**安裝步驟**
1. 於專案根目錄建立並啟用虛擬環境（建議）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. 安裝相依套件

```powershell
pip install -r requirements.txt
```

3. 確認模型檔 `face_mask_model.pth` 存在於專案根目錄（與 `app.py` 同層級）。

**在本機執行（開發 / 測試）**

```powershell
streamlit run app.py
```

瀏覽器將會自動開啟或在終端顯示本機網址（通常是 `http://localhost:8501`）。若 `app.py` 支援攝影機功能，請允許瀏覽器使用攝影機；或上傳 `samples/` 中的測試影像。

**部署到 Streamlit Cloud（快速教學）**
1. 將專案推到 GitHub（建立新的 repo 或使用現有 repo）。
2. 登入 https://share.streamlit.io 並連結你的 GitHub 帳號。
3. 新增應用：選擇 repository、branch（如 `main`）與 `app.py` 作為「主執行檔」。
4. 若檔案很大（例如大型模型），請確認是否需改用外部儲存或 Git LFS；Streamlit Cloud 有檔案大小限制。

**注意事項 / 疑難排解**
- 若出現 ImportError 或找不到套件，請確認已執行 `pip install -r requirements.txt`，並且使用正確的 Python 環境。
- 若程式找不到 `face_mask_model.pth`，請確認該檔案位於專案根目錄，或修改 `app.py` 中的模型路徑設定。
- 若要使用 GPU 加速，請在支援 CUDA 的環境中安裝適合的 PyTorch 版本，並在 `app.py` 中設定 device 為 `cuda`。

**常見命令（PowerShell 範例）**

```powershell
# 建立並啟用虛擬環境
python -m venv .venv; .\.venv\Scripts\Activate.ps1

# 安裝相依套件
pip install -r requirements.txt

# 啟動 Streamlit 應用
streamlit run app.py
```
