# Name That LLM — Grandmaster Authorship Attribution System (`ntl-gm`)

نظام ذكاء اصطناعي متكامل ومصمم للمنافسة على **المركز الأول (0.820+ Balanced Accuracy)** في مسابقة Kaggle **Name That LLM** (تصنيف 18 نموذجاً لغوياً رائداً من 6 مختبرات ذكاء اصطناعي).

## المعمارية الهندسية (5 ركائز للفوز بالمركز الأول)

1. **مواءمة النطاق للبيانات الخارجية (`src/ntl_gm/data/domain_align.py`)**:
   - تنظيف الـ Markdown والفقرات المتعددة ومطابقة طول النصوص (40–250 كلمة) + موازنة Kish ESS لتجنب انزياح النطاق عند التدريب المسبق (Stage 1).
2. **التحقق المتقاطع الخالي من التسريب (`src/ntl_gm/data/splits.py`)**:
   - `StratifiedGroupKFold` حسب `prompt_id` + عزل النصوص المتطابقة/شبه المتطابقة باستخدام DSU.
3. **النماذج متعددة العمود الفقري (`src/ntl_gm/models/`)**:
   - **Multi-Backbone Two-Stage Causal LLM LoRA** (`llm_lora.py`): دعم `Qwen3-14B-Base`, `Qwen2.5-14B`, `Qwen3-8B-Base` مع:
     - قص الطبقات (`Truncated Trunk`: 24/27/32 طبقة).
     - **حجب مصرف الانتباه (`Attention-Sink Masking: mask[:, 0] = 0`)** لإزالة تضخم التوكن الصفري (100x) الذي يدمر التعميم على الـ prompts غير المرئية.
     - دمج متعدد العمق (`Multi-Depth Layer Fusion`) + `Mean + Std Pooling`.
   - **متخصصو الأشقاء (`sibling_specialists.py`)**: نماذج مخصصة للفصل داخل العائلات المتقاربة (`gpt-5.6-luna/sol/terra`, `gemini-3.6/3.7/3.8-flash`, `claude-opus-4-6/4-8/5`, `glm-5.3/flash`).
   - **4-View Stylometric + N-Gram LinearSVC (`linear_svc.py`)**: يحتفظ بكلمات التوقف وعلامات الترقيم الدقيقة (`—`, `–`, علامات الاقتباس، تشتت طول الجمل).
4. **الاستنتاج الجماعي عند الاختبار (`src/ntl_gm/inference/`)**:
   - تجميع نصوص الاختبار حسب الـ Prompt (`prompt_cluster.py`).
   - إزالة تحيز الموضوع داخل كل مجموعة (`Twin Centering`).
   - موازنة **Partial Sinkhorn** (آمنة ضد اختلاف نسب الفئات بين Public و Private LB).
   - تخصيص **Hungarian 1-to-1** على المجموعات الكثيفة (12–18 نصاً لنفس الـ Prompt).
5. **التحقق الصارم من ملف التسليم (`submission.py`)**:
   - فحص الأعمدة، عدم وجود قيم فارغة أو مكررة، ومطابقة جميع التسميات الـ 18 الرسمية قبل كتابة `submission.parquet`.

## التشغيل والاختبار المحلي

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python3 scripts/run_smoke_test.py
```
