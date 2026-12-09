# Submission checklist (Lab 01, Group 13)

Deadline: **Friday 11/12/2026**, on Moodle, uploaded by one representative (brief, section 4).
The archive is built and checked by `tools/package_submission.py`; run it with the environment made from `requirements.txt` (README, "Run it"). Each step has an English line and a Vietnamese line. Owners follow the "Who does what" table of `README.md`.

1. [ ] **Freeze the code** (Kiệt merges; each notebook owner reruns). All pull requests are merged into `main`. Each owner runs their notebook with *Restart & Run All* in the pinned environment and commits the saved outputs; `python -m unittest discover tests` passes.
   *VI: Mọi pull request đã merge vào `main`; mỗi người chạy lại notebook của mình bằng Restart & Run All trong môi trường đúng phiên bản rồi commit; các kiểm thử đều qua.*

2. [ ] **Demo video** (Đức). About 2 to 4 minutes of the app (`python -m streamlit run app.py`): *Predict* (change carat and the grades, read the price and the 95% interval), *Explore*, *Compare models* (test and cross-validation), *Coefficients and tests*. Save it as MP4 (H.264, 720p is enough, ideally under 50 MB) and keep it outside the repository folder. If the recording is MKV, OBS's *File > Remux Recordings* turns it into MP4.
   *VI: Đức quay video demo khoảng 2–4 phút gồm các thẻ Predict, Explore, Compare models, Coefficients and tests; lưu dạng .mp4 (H.264, 720p là đủ, nên dưới 50 MB), để ngoài thư mục repo.*

3. [ ] **Report PDF** (Kiệt compiles; Quân does the final read-through; section owners check their sections). The cover gives the group number and the five members; section 6 (Ứng dụng) says that the complete code is inside `Group 13.zip` (the GitHub repository is private), unless the repository is made public before the deadline; 10 to 20 pages are recommended. Build it into `report/build/` (git-ignored) or keep it outside the repository.
   *VI: Kiệt biên dịch PDF, Quân đọc lại lần cuối; bìa có số nhóm và đủ 5 thành viên; mục 6 (Ứng dụng) ghi rõ mã nguồn đầy đủ nằm trong `Group 13.zip` (repo GitHub đang để riêng tư); nên 10–20 trang; biên dịch PDF vào `report/build/` (git bỏ qua thư mục này) hoặc để ngoài thư mục repo.*

4. [ ] **Build with `--verify`** (the representative, on an up-to-date `main`). From the repository root:
   `python tools/package_submission.py --report "PATH/TO/report.pdf" --video "PATH/TO/demo.mp4" --verify`
   It must print `wrote ... Group 13.zip` and no `[fail]` line; read every `[warn]` line (notebook run order, page count, size, git state). Rebuild after any later change: the archive is always built last. A trial run before the PDF and the video exist: `--draft --verify` writes `Group 13 (draft).zip`, which is never uploaded.
   *VI: Người nộp đứng ở thư mục gốc repo (nhánh `main` mới nhất) chạy lệnh trên; phải thấy dòng `wrote ... Group 13.zip` và không có dòng `[fail]`; đọc kỹ các dòng `[warn]`. Sửa gì sau đó thì đóng gói lại. Bản `--draft` chỉ để thử, không nộp.*

5. [ ] **Check the size and the contents** (the representative). Compare the size printed by the script with the "Maximum file size" shown on the Moodle upload page; if it is larger, make the video smaller and rebuild. Open the zip: one folder `Group 13/` with `data/`, the code (`common.py`, `app.py`, `eda/`, `models/`, `tests/`, `tools/`), `requirements.txt`, `video/`, `report/` (the PDF and its LaTeX source) and `LINKS.md`.
   *VI: So dung lượng script in ra với giới hạn "Maximum file size" trên trang nộp Moodle (lớn quá thì nén video nhỏ lại rồi đóng gói lại); mở zip kiểm tra có đủ thư mục `Group 13/` với dữ liệu, mã nguồn, `requirements.txt`, video, báo cáo (PDF và mã nguồn LaTeX) và `LINKS.md`.*

6. [ ] **Upload** (the representative). Upload exactly `Group 13.zip` (with the space, not renamed) before the deadline. Download it back and compare its SHA-256 with the one the script printed: PowerShell `Get-FileHash "Group 13.zip"`, Linux `sha256sum "Group 13.zip"`, macOS `shasum -a 256 "Group 13.zip"`.
   *VI: Nộp đúng tệp `Group 13.zip` (có dấu cách, không đổi tên) trước hạn; tải lại về và so mã SHA-256 với mã script đã in.*

7. [ ] **Links** (Kiệt for the repository and the Drive copy of the video). `LINKS.md` in the archive gives the OpenML dataset link and says that the complete source code is in the archive (folder `Group 13/`); it gives no GitHub link, because the repository is private. Only if the repository is made public before the deadline, add `--code-url LINK`. The video is in the archive; report section 6 also gives its Google Drive copy: check that the link opens for "anyone with the link", then build with the same link in `--video-url LINK`, which `LINKS.md` lists as also online. A dataset or code link that cannot be opened costs 50% of the score (brief, section 4).
   *VI: `LINKS.md` trong zip có link dữ liệu OpenML và ghi rõ toàn bộ mã nguồn nằm trong zip (thư mục `Group 13/`); không có link GitHub vì repo để riêng tư (chỉ khi repo được mở công khai trước hạn mới thêm `--code-url LINK`). Video nằm trong zip; mục 6 của báo cáo có thêm link Google Drive: kiểm tra link mở được với quyền "ai có link đều xem được", rồi đóng gói với đúng link đó trong `--video-url LINK`. Link không mở được bị trừ 50%.*

8. [ ] **Keep git clean** (everyone). Never commit `Group 13.zip`, the video or the report PDF; `.gitignore` ignores `*.zip`, `*.mp4`, `report/build/` and `report/*.pdf`.
   *VI: Không commit `Group 13.zip`, video hay PDF báo cáo lên git.*
