# GitHub 업로드 가이드

## 1. GitHub에서 새 저장소 만들기

저장소 이름 예시:

```text
used-price-ai-model
```

README, .gitignore, License는 GitHub에서 추가하지 말고 빈 저장소로 생성합니다.

## 2. 압축 풀기

`used-price-ai-model.zip` 압축을 풀고, VS Code에서 `used-price-ai-model` 폴더를 엽니다.

## 3. Git 초기화 및 업로드

VS Code 터미널에서 아래 명령어를 순서대로 입력합니다.

```bash
git init
git remote add origin https://github.com/깃허브아이디/used-price-ai-model.git
git add .
git commit -m "Add used price prediction AI project"
git branch -M main
git push -u origin main
```

이미 origin이 있다고 나오면 아래 명령어로 주소를 다시 설정합니다.

```bash
git remote set-url origin https://github.com/깃허브아이디/used-price-ai-model.git
```

## 4. 수정 후 다시 올릴 때

```bash
git add .
git commit -m "Update used price prediction AI project"
git push origin main
```
