**Tor 웹사이트 지문 데이터 분석 및 전처리**

**실험 방법**

1. 과제에 제공된 파일은 '***unmon\_standard10.pkl***'이지만 이 ipynb 파일에서는 지속적으로 발생하는 오류로 인해 원본의 복사본인 '***unmon\_standard10\_2.pkl'***을 대신 사용하였습니다. 원본 파일 사용 시 세 번째 코드셀\[3\]의 5번 줄을 UNMON\_PATH \= DATA\_DIR / 'unmon\_standard10.pkl'으로 수정 후 실행해 주세요.  
2. Google Colab 기준 왼쪽의 도구 중 파일을 선택합니다. Google Drive에서 'drive/MyDrive/' 에 새로운 폴더를 생성(해당 실험에서는 'DataAnalysis'로 설정)합니다.  생성한 폴더에 '***mon\_standard.pkl'***,  ***\`unmon\_standard10.pkl\`***을 업로드합니다.  
   RAM 에러 발생 시 ***\`unmon\_standard10.pkl\`*** 파일 대신 ***'unmon\_standard10\_3000.pkl'***  파일을 업로드합니다(세 번째 코드셀\[3\]의 5번 줄 수정).  
3. 코드 셀을 순서대로 모두 실행합니다.  
4. 다섯 번째 코드셀\[5\]은 '***unmon\_standard10.pkl'*** 파일에 오류가 발생했는지 확인을 위한 코드로 반드시 실행하지 않아도 됩니다. 여섯 번째 코드셀\[6\] 실행 시 문제가 발생하면 \[5\]코드 결과에서 파일 크기에 문제가 있지 않은지 확인합니다.  
5. 실행코드 부분까지 완료하면 Drive에 생성된 \`DataAnalysis/tor\_output\` 폴더에서 CSV와 PNG 파일을 확인합니다. 세 번째 코드셀\[3\]의 6 번째 줄에서 설정한 이름의 폴더에 파일이 생성됩니다.  
   

**실험에 대한 추가 설명**

 이 분할은 전처리 단계의 기본 80/20 train/test 분할입니다. 이후 K-fold 검증이나 튜닝을 할 때는 각 학습 fold에서만 scaler를 fit하고, 검증 fold에는 transform만 적용해 데이터 누수를 막아야 합니다. 위 분할·label 설명과 데이터 누수 방지 문장은 실험 절차를 재현하고 해석하는 데 중요합니다.

## **tor\_output에 생성된 파일 확인 및 해석**

<img width="2240" height="640" alt="monitored_traces_per_class" src="https://github.com/user-attachments/assets/bd3a35da-d6ea-4a93-b37d-2bf3ce95ce7a" />

***monitored\_traces\_per\_class.png:*** 클래스마다 count가 200이면 클래스 수가 균형을 이룹니다. 결과 이미지에서 95개 monitored 클래스의 막대가 모두 200개이므로 monitored 데이터의 클래스별 표본 수는 균형을 이룹니다. 분류 실험에서 특정 monitored 클래스만 표본이 훨씬 많아서 생기는 불균형은 없어 보입니다. 

<img width="1280" height="640" alt="trace_length_distribution" src="https://github.com/user-attachments/assets/3b0d49c2-de9a-4176-8693-5055d033f9b2" />

***trace\_length\_distribution.png:*** trace별 이벤트 수 분포 그래프로 매우 짧은 trace나 긴 꼬리가 있는지 확인하였습니다. trace 길이가 짧은 쪽부터 약 5,000개 이벤트 부근까지 넓게 분포하고, 길이가 길어질수록 밀도가 낮아지는 모습입니다. 동시에 10,000개 부근에 뚜렷한 집중이 보입니다. 데이터가 최대 10,000개 이벤트 길이로 제한되었을 가능성이 있지만, 그래프만으로 실제로 정확히 10,000개에서 잘렸다고 단정할 수는 없습니다.

<img width="2240" height="640" alt="trace_duration_by_label" src="https://github.com/user-attachments/assets/989a405c-be48-4ed6-8e3b-676026998ea1" />

***trace\_duration\_by\_label.png:*** label별 trace 시간 범위를 비교합니다. label에 따라 duration의 중앙값과 분포 폭이 상당히 다릅니다. 어떤 label은 중앙값이 짧은 편이고, 어떤 label은 더 긴 편입니다. 이는 trace의 시간 범위가 사이트별로 달라질 수 있음을 보여줍니다. 상자(Box)와 수염(Whisker)이 넓은 label은 같은 label 안에서도 trace마다 duration 차이가 크다고 볼 수 있습니다. 그래프의 이상치 점은 가독성을 위해 표시하지 않았지만, 데이터에서 제거한 것은 아닙니다. label \-1은 unmonitored 데이터입니다. duration 차이가 분류에 도움이 될 가능성은 있지만, 이 그림만으로 실제 분류 성능을 판단할 수는 없습니다.

<img width="1280" height="800" alt="incoming_vs_outgoing_event_counts" src="https://github.com/user-attachments/assets/82b15136-9686-4b36-a1b9-f9fbdc6a6710" />

***incoming\_vs\_outcoming\_event\_counts.png:*** incoming/outgoing 수의 관계를 표본 최대 5,000건으로 봅니다. 대체로 outgoing 이벤트 수가 늘어날수록 incoming 이벤트 수도 늘어나는 경향이 보입니다. 이 관계는 두 값이 모두 trace의 전체 이벤트 수와 관련되므로 나타날 수 있습니다. 따라서 두 방향의 이벤트 수가 독립적으로 강한 관계를 가진다고 바로 결론 내리기보다는, 전체 trace 길이에 따라 함께 증가하는 경향으로 해석하는 편이 적절합니다. 오른쪽 위쪽 경계가 아래로 기울어지게 이어지는 모양은 전체 trace 길이에 상한이 있을 때 나타날 수 있는 형태입니다. 앞의 길이 그래프에서 확인한 10,000개 부근 집중과 함께 살펴볼 만합니다. 점의 색은 label을 나타내지만 범례가 없고 label 수도 많아, 색으로 특정 사이트를 구분하기는 어렵습니다.

***openworld\_train.csv, openworld\_test.csv***: monitored와 unmonitored를 합친 open-world train/test 데이터으로 label은 다중 클래스용, binary\_y는 이진 분류용입니다.

***monitored\_class\_counts.csv***: monitored 클래스별 표본 수를 확인할 수 있습니다. 클래스당 200개인지 점검할 때 사용됩니다.

***monitored\_features\_split.csv***: closed-world 실험을 위한 monitored 데이터에 train/test 구분을 표시한 파일입니다.

***unmonitored\_features\_split.csv***: unmonitored 데이터의 train/test를 구분한 파일입니다.

***class\_summary.csv***: label별 trace 수, 길이·시간·방향 통계. 데이터 특성을 정리할 때 사용됩니다.

***trace\_features.csv***: monitored와 unmonitored 전체의 요약 feature 테이블입니다.
