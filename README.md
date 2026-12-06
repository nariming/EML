## **Tor Website Fingerprinting Data Analysis and Preprocessing**

### **Experimental Procedure**

1. The file provided for the assignment is '***unmon\_standard10.pkl***'. However, because this notebook repeatedly encountered errors with that file, it uses a copy of the original named '***unmon\_standard10\_2.pkl***'. To use the original file, change line 5 of the third code cell\[3\] to UNMON\_PATH \= DATA\_DIR / '***unmon\_standard10.pkl***'.
2. In Google Colab, select **Files** from the tools on the left. In Google Drive, create a new folder under 'drive/MyDrive/'(this experiment uses 'DataAnalysis'). Upload '***mon\_standard.pkl***' and  '***\unmon\_standard10.pkl\***' to that folder. If you encounter a RAM error, upload '***\unmon\_standard10.pkl\***' instead of '***unmon\_standard10\_3000.pkl***' and update line 5 of the third code cell\[3\] accordingly.  
3. Run all code cells in order.
4. The fifth code cell\[5\] checks whether an error occurred with '***unmon\_standard10.pkl***'. You do not have to run it unless you want to check the file. If an error occurs when running code cell\[6\], check the output of cell\[5\] to see whether the file size is incorrect.
5. After the execution code has finished, check the CSV and PNG files in the \`DataAnalysis/tor\_output\` folder. The files are saved in the folder named on line 6 of the third code cell\[3\].  
   

### **Additional Notes on the Experiment**

 This is a basic 80/20 train/test split created during preprocessing. For subsequent K-fold validation or hyperparameter tuning, fit the scaler on each training fold only, then use it to transform the corresponding validation fold. This prevents data leakage. The split, label, and data leakage notes above are important for reproducing and interpreting the experimental procedure.


### **Reviewing and Interpreting Files in `tor_output`**

<img width="2240" height="640" alt="monitored_traces_per_class" src="https://github.com/user-attachments/assets/bd3a35da-d6ea-4a93-b37d-2bf3ce95ce7a" />

***monitored\_traces\_per\_class.png:*** Check whether each class has 200 traces. In the generated graph, all 95 monitored classes have 200 traces, so the monitored data is balanced across classes. There does not appear to be a class imbalance caused by some monitored classes having many more samples than others.

<img width="1280" height="640" alt="trace_length_distribution" src="https://github.com/user-attachments/assets/3b0d49c2-de9a-4176-8693-5055d033f9b2" />

***trace\_length\_distribution.png:*** Shows the distribution of the number of events per trace and can be used to check for unusually short traces or a long tail. Trace lengths are broadly distributed from short traces up to around 5,000 events, and density generally decreases as trace length increases. There is also a pronounced concentration near 10,000 events. The data may be limited to a maximum trace length of 10,000 events, but the graph alone cannot confirm that traces were truncated at exactly 10,000 events.

<img width="2240" height="640" alt="trace_duration_by_label" src="https://github.com/user-attachments/assets/989a405c-be48-4ed6-8e3b-676026998ea1" />

***trace\_duration\_by\_label.png:*** Compares trace duration across labels. The median and spread of duration vary considerably by label. Some labels have shorter median durations, while others have longer ones. This suggests that trace time ranges may differ by website. Labels with wide boxes and whiskers have substantial duration variation among traces within the same label. Outlier points are hidden for readability, but they have not been removed from the data. Label `-1` represents unmonitored data. Duration differences may be useful for classification, but this graph alone cannot establish actual classification performance.

<img width="1280" height="800" alt="incoming_vs_outgoing_event_counts" src="https://github.com/user-attachments/assets/82b15136-9686-4b36-a1b9-f9fbdc6a6710" />

***incoming\_vs\_outcoming\_event\_counts.png:*** Shows the relationship between incoming and outgoing event counts for a sample of up to 5,000 traces. In general, the number of incoming events tends to increase as the number of outgoing events increases. This may occur because both counts are related to the total number of events in a trace. Therefore, it is more appropriate to interpret this as a tendency for both counts to increase with trace length than to conclude that the two directional counts have a strong independent relationship. The downward-sloping upper boundary may result from a maximum limit on total trace length. It is worth considering alongside the concentration near 10,000 events in the trace length graph. Point colors represent labels, but there are many labels and no legend, so individual websites cannot be identified reliably by color.

***openworld\_train.csv, openworld\_test.csv:*** Open-world training and test data containing both monitored and unmonitored samples. `label` is used for multiclass classification, and `binary_y` is used for binary classification.

***monitored\_class\_counts.csv:*** Contains the number of samples in each monitored class. Use it to check whether each class has 200 samples.

***monitored\_features\_split.csv:*** Monitored data with train/test assignments for the closed-world experiment.

***unmonitored\_features\_split.csv:*** Unmonitored data with train/test assignments.

***class\_summary.csv:*** Contains the number of traces and summary statistics for trace length, duration, and direction by label. Use it to describe the characteristics of the data.

***trace\_features.csv:*** A summary feature table containing both monitored and unmonitored data.
