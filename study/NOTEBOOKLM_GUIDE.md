# NOTEBOOKLM_GUIDE.md — Google NotebookLM 딥다이브 팟캐스트 학습 가이드

> ### 📌 [필수 체크리스트] Google NotebookLM에 업로드할 추천 소스 파일 목록
> NotebookLM은 `.py` 확장자를 직접 업로드할 수 없으므로, 아래 **5개 파일**만 소스로 추가하면 최적의 딥다이브 오디오 오버뷰를 생성할 수 있습니다.
>
> - [ ] `NOTEBOOKLM_FULL_SOURCE.txt` *(필수 — 2단 주석이 포함된 순수 프로덕션 소스 코드 7개 파일 통합본)*
> - [ ] `스터디.md` *(필수 — 과제 요구사항 전문, 1:1 매핑표, 일상 비유 해설)*
> - [ ] `REPORT.md` *(필수 — 엔지니어링 의사결정 및 `max_features` 불안정 정렬 트러블슈팅)*
> - [ ] `README.md` *(권장 — 필수 3단 구성 리포트 및 실제 오분류 6건 분석)*
> - [ ] `study/3개월차_주니어_완전정복_가이드.md` *(권장 — 전문용어 선정의 및 초보자 Q&A)*
>
> *소스 코드 수정 시 `python scripts/build_notebooklm_source.py`를 실행하면 `NOTEBOOKLM_FULL_SOURCE.txt`가 즉시 갱신됩니다.*

---

## 1. 팟캐스트 컨셉 및 호스트 페르소나
* **호스트 A (시니어 NLP 아키텍트)**: 수식과 NumPy 벡터화 연산의 본질, Scikit-learn과의 `6.661e-16` 오차 검증 비하인드, Data Leakage 방어 원칙을 짚어줍니다.
* **호스트 B (3개월 차 주니어 멘토)**: 도서관 색인 사서, 나침반 각도기, 우체국 분류기 같은 일상 비유로 초보자가 귀로만 들어도 직관적으로 이해하게 풀어줍니다.

## 2. 대화 유도용 핵심 스토리 & 질문 리스트
1. *"단어의 빈도만 세는 BoW(Bag of Words)로 정말 문서의 주제를 94%나 맞힐 수 있을까요?"*
2. *"Scikit-learn은 한 줄이면 끝나는 TF-IDF를 굳이 NumPy로 밑바닥부터 구현하면서, `max_features=3000`을 켰다가 왜 `vocab_match=False`라는 함정에 빠졌고 어떻게 `6.661e-16`까지 맞췄을까요?"*
3. *"실제 테스트셋에서 `sci.med` 글이 `comp.graphics`로 오분류된 `doc_id=272`와 `doc_id=1786` 사례는 왜 BoW의 구조적 한계를 완벽히 보여줄까요?"*

## 3. 핵심 기술적 결정 3가지 & 일상 비유
1. **Smooth IDF + L2 정규화**: *"도서관에서 모든 책에 다 나오는 흔한 단어는 점수를 깎고(IDF), 10쪽짜리 책과 1,000쪽짜리 책이 공정하게 겨루도록 화살표 길이를 똑같이 1m로 맞춥니다(L2)."*
2. **Train 전용 `fit()`으로 Data Leakage 차단**: *"시험 문제(20%)에 나오는 단어를 미리 보고 단어장을 만들면 컨닝입니다. 공부용(80%)만으로 단어장을 만들어야 진짜 실력을 잴 수 있습니다."*
3. **결정론적 필터링(`min_df=5, max_df=0.85`)**: *"동점자 추첨(불안정 정렬)이 개입하는 `max_features` 대신 명확한 합격선으로 자르니 Scikit-learn과 소수점 16번째 자리까지 완벽히 일치했습니다."*

## 4. 3개월 차 주니어가 꼭 챙겨야 할 청취 포인트 3가지
1. **TF × IDF × L2 정규화**가 각각 어떤 편향(긴 문서 편향, 흔한 단어 편향)을 해결하는지 구분하기
2. **코사인 유사도**가 거리가 아니라 **두 화살표 사이의 각도(방향)**를 재는 이유 이해하기
3. **BoW의 3대 한계**(어순/부정 상실, 다의어 충돌, OOV 소실)가 왜 N-gram과 BERT 같은 현대 NLP로 이어졌는지 흐름 잡기

---

## 5. NotebookLM `Customize Audio Overview` 복사용 프롬프트

### 한국어 전용 프롬프트
```text
시니어 NLP 엔지니어와 3개월 차 주니어 개발자의 멘토가 나누는 흥미진진한 기술 팟캐스트 형식으로 진행해주세요.
1) 순수 NumPy만으로 TF-IDF와 코사인 유사도 검색 엔진을 구현한 원리를 도서관 사서와 나침반 비유로 쉽게 설명하고,
2) max_features=3000에서 Scikit-learn의 불안정 정렬(quicksort) 때문에 vocab_match=False가 났다가 min_df=5로 6.661e-16 오차를 달성한 트러블슈팅 스토리를 드라마틱하게 다뤄주세요.
3) 마지막으로 Logistic Regression 94.08% 정확도에도 불구하고 doc_id=272("lose sci.image.processing")와 doc_id=1786("ROC curve FTP")가 왜 오분류됐는지 BoW 한계와 연결해 마무리해주세요.
```

### English Prompt
```text
Host a lively deep-dive podcast between a Senior NLP Architect and a Junior Developer Mentor discussing this pure-NumPy TF-IDF search and classification project on 20 Newsgroups (3,799 docs, 4 categories).
Highlight: (1) how TF, Smooth IDF, L2 normalization, and cosine similarity work using intuitive everyday analogies; (2) the real-world debugging story where sklearn's unstable np.argsort tie-breaking at max_features=3000 caused a vocabulary mismatch, and how switching to deterministic min_df=5, max_df=0.85 achieved 6.661e-16 max absolute difference and 94.08% accuracy; (3) concrete misclassified examples (doc_id=272 and 1786) illustrating BoW's blindness to negation, context, and polysemy.
```
