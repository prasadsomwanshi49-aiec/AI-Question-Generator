"""Create a reproducible starter dataset and clean it."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
RAW = DATA / "engineering_questions.csv"
CLEAN = DATA / "cleaned_questions.csv"

ROWS = [
("DBMS","Normalization","Easy","What is database normalization?","Database normalization organizes data into related tables to reduce redundancy and improve data integrity."),
("DBMS","Normalization","Medium","Explain how 2NF differs from 1NF.","1NF requires atomic values and no repeating groups. 2NF additionally removes partial dependency of non-key attributes on a part of a composite candidate key."),
("DBMS","Normalization","Hard","A table stores StudentID, StudentName, CourseID, CourseName and Instructor. Explain likely anomalies and propose a normalized design.","The table can cause update, insertion and deletion anomalies. Separate Student, Course and Enrollment relations, and model Instructor separately if instructors can teach multiple courses. Define primary and foreign keys."),
("DBMS","Keys","Easy","What is a primary key?","A primary key is a column or set of columns that uniquely identifies each row and cannot contain NULL values."),
("DBMS","Keys","Medium","Differentiate primary key and foreign key.","A primary key uniquely identifies rows in its own table. A foreign key references a candidate or primary key in another or the same table to enforce referential integrity."),
("DBMS","Transactions","Medium","What do the ACID properties guarantee?","Atomicity, Consistency, Isolation and Durability describe reliable transaction behavior: all-or-nothing execution, valid states, controlled concurrency and persistence after commit."),
("DBMS","Transactions","Hard","Two transactions update the same bank balance concurrently. Explain a possible anomaly and how isolation helps.","A lost update can occur if one transaction overwrites another's change. Appropriate isolation or locking/MVCC mechanisms coordinate concurrent access and preserve a serializable or otherwise specified consistency level."),
("DBMS","SQL Joins","Easy","What is an INNER JOIN?","An INNER JOIN returns rows where the join condition matches in both tables."),
("DBMS","Indexing","Medium","How can a B-tree index improve a database query, and what is one trade-off?","It can reduce the rows/pages scanned for selective lookups and ordered range queries. It consumes storage and adds maintenance work during inserts, updates and deletes."),
("DBMS","Concurrency","Hard","A transaction reads a row twice and gets different values because another transaction committed an update. Name the phenomenon and explain a remedy.","This is a non-repeatable read. A stronger isolation level or suitable locking/versioning can ensure repeated reads observe a consistent version."),
("Python","Data Types","Easy","What is the difference between a list and a tuple?","A list is mutable, while a tuple is immutable after creation. Both are ordered sequences and can contain mixed types."),
("Python","Loops","Easy","What does a for loop do in Python?","A for loop iterates over the items of an iterable, executing its body once for each item."),
("Python","Functions","Medium","Explain the purpose of a return statement in a function.","return ends the function call and sends a value back to the caller. Without an explicit return value, a Python function returns None."),
("Python","OOP","Medium","Differentiate a class and an object with an example.","A class defines attributes and behavior; an object is an instance created from that class. For example, Car is a class and a particular car variable is an object."),
("Python","Exceptions","Hard","A file-reading program fails when the file is absent. Explain how exception handling can make it robust.","Place file access in a try block, catch FileNotFoundError with a useful message or recovery path, and use a context manager so an opened file is closed reliably."),
("Python","Comprehensions","Medium","Rewrite the idea of collecting squares of even numbers from 1 to 10 using a list comprehension.","Use [n*n for n in range(1, 11) if n % 2 == 0]. It filters even values and maps each selected value to its square."),
("Python","Dictionary","Easy","What is a dictionary in Python?","A dictionary is a mutable mapping that stores key-value pairs. Keys must be hashable and are unique."),
("Python","Generators","Hard","Why might a generator be preferable to building a large list?","A generator yields values lazily, often reducing peak memory when items can be processed sequentially. It is generally consumed as it is iterated."),
("Python","Modules","Medium","What is the purpose of a Python module?","A module is a Python file containing reusable definitions such as functions, classes and variables that can be imported by other code."),
("Python","Debugging","Hard","A loop unexpectedly skips items while removing elements from a list. Explain the cause and a safer approach.","Mutating a list while iterating over it changes indices and can skip elements. Build a filtered new list or iterate over a copy."),
("Machine Learning","Regression","Easy","What is supervised learning?","Supervised learning trains a model using examples that contain input features and known target labels or values."),
("Machine Learning","Regression","Medium","What is the difference between regression and classification?","Regression predicts continuous numerical values, while classification predicts discrete classes or categories."),
("Machine Learning","Overfitting","Medium","Explain overfitting and give two ways to reduce it.","Overfitting occurs when a model fits training-specific noise and generalizes poorly. Regularization, more representative data, early stopping, augmentation or simpler models can help."),
("Machine Learning","Evaluation","Easy","What does accuracy measure in classification?","Accuracy is the fraction of evaluated examples whose predicted class matches the true class."),
("Machine Learning","Evaluation","Hard","A medical classifier has 99% accuracy but misses many positive cases. Which metrics should be examined and why?","Examine recall/sensitivity, precision, F1 and the confusion matrix. High accuracy can hide poor detection when classes are imbalanced; recall measures the fraction of actual positives found."),
("Machine Learning","Feature Scaling","Medium","Why is feature scaling important for some machine-learning algorithms?","Algorithms based on distances or gradient optimization can be dominated by features with large numeric scales. Standardization or normalization can make feature contributions more comparable."),
("Machine Learning","Decision Trees","Medium","How does a decision tree choose a split?","It evaluates candidate splits using an impurity or information criterion such as Gini decrease, entropy/information gain or variance reduction, depending on the task."),
("Machine Learning","Validation","Hard","Why should preprocessing be fitted only on the training split?","Fitting preprocessing on all data leaks information from validation/test examples into training. Fit transformations on training data and apply the learned parameters to held-out data."),
("Machine Learning","Clustering","Easy","What is clustering?","Clustering is an unsupervised learning task that groups data points based on similarity without requiring predefined labels."),
("Machine Learning","Bias Variance","Hard","Describe the bias-variance trade-off and how it affects model selection.","High bias can underfit while high variance can overfit. Model selection seeks a balance that minimizes generalization error, assessed using validation data or cross-validation."),
("Artificial Intelligence","Search","Easy","What is a heuristic in AI search?","A heuristic estimates the remaining cost or distance from a state to a goal and can guide informed search."),
("Artificial Intelligence","A Star","Medium","What are g(n) and h(n) in the A* evaluation function?","g(n) is the path cost from the start to node n; h(n) estimates the cost from n to a goal. A* ranks nodes using f(n)=g(n)+h(n)."),
("Artificial Intelligence","Knowledge Representation","Medium","What is knowledge representation in AI?","It is the way an AI system encodes facts, relationships and rules so that it can reason or make decisions."),
("Artificial Intelligence","Expert Systems","Easy","What are the main components of a rule-based expert system?","Common components include a knowledge base of rules/facts and an inference engine that applies rules to known facts."),
("Artificial Intelligence","Planning","Hard","A delivery robot must visit several locations while avoiding blocked paths. Describe how AI planning/search can model this task.","Represent locations and robot status as states, legal moves as actions with costs, the delivery requirements as goal conditions, and blocked paths as unavailable transitions. Search for a valid low-cost plan."),
("Artificial Intelligence","NLP","Medium","What is tokenization in natural language processing?","Tokenization splits text into units such as words, subwords or characters for downstream processing."),
("Artificial Intelligence","Neural Networks","Easy","What is an activation function?","An activation function transforms a neuron's weighted input and introduces non-linearity into a neural network."),
("Artificial Intelligence","Ethics","Hard","An automated admissions model performs worse for one demographic group. Identify two responsible steps before deployment.","Audit data and outcomes for representational and measurement bias, investigate causes with affected stakeholders, improve data or methods, document limitations and monitor fairness before deployment."),
("Artificial Intelligence","Agents","Medium","What is a rational agent in AI?","A rational agent selects actions expected to maximize its performance measure based on its percept history and available knowledge."),
("Artificial Intelligence","Search","Hard","When can breadth-first search be preferable to depth-first search? State its limitation.","BFS is useful when edges have equal cost and a shallowest solution is desired; it is complete under finite branching but can require substantial memory because it stores a frontier level."),
("Operating Systems","Processes","Easy","What is a process?","A process is a program in execution together with its current state and allocated resources."),
("Operating Systems","Threads","Medium","Differentiate a process and a thread.","Processes have separate address spaces by default, while threads within a process share its address space and resources but have their own execution state and stack."),
("Operating Systems","Scheduling","Medium","What is round-robin CPU scheduling?","Round-robin assigns each ready process a fixed time quantum in cyclic order, preempting a process when its quantum expires if it has not finished."),
("Operating Systems","Deadlocks","Hard","State the four necessary conditions for deadlock.","Mutual exclusion, hold and wait, no preemption and circular wait must all hold for a deadlock to be possible."),
("Operating Systems","Memory","Easy","What is virtual memory?","Virtual memory gives processes an abstraction of a large address space and allows the OS to map virtual addresses to physical memory, with storage backing when needed."),
("Operating Systems","Paging","Medium","What is a page fault?","A page fault occurs when a process accesses a virtual page that is not currently mapped as present in physical memory; the OS handles it, possibly loading the page from storage."),
("Operating Systems","Synchronization","Hard","Why is a mutex needed when multiple threads update a shared counter?","Without synchronization, concurrent read-modify-write operations can interleave and lose updates. A mutex protects the critical section so only one thread modifies the counter at a time."),
("Operating Systems","File Systems","Easy","What is the role of a file system?","A file system organizes, names, stores and retrieves files and directories on a storage device."),
("Operating Systems","Scheduling","Hard","A batch system has many short jobs and one long job. Compare FCFS and shortest-job-first behavior.","FCFS serves arrival order and may make short jobs wait behind a long job. SJF favors short jobs and can reduce average waiting time when burst lengths are known, but long jobs may starve."),
("Operating Systems","System Calls","Medium","What is a system call?","A system call is a controlled interface through which a user program requests a service from the operating-system kernel."),
("Computer Networks","OSI Model","Easy","How many layers are in the OSI reference model?","The OSI reference model has seven layers."),
("Computer Networks","TCP","Medium","Why does TCP use sequence numbers and acknowledgements?","Sequence numbers identify byte positions and acknowledgements indicate received data, supporting ordered delivery and retransmission of missing data."),
("Computer Networks","IP","Easy","What is the purpose of an IP address?","An IP address identifies a network interface for logical addressing and packet routing across IP networks."),
("Computer Networks","DNS","Medium","What does DNS do when a user visits a website by name?","DNS resolves a domain name to relevant resource records, commonly an IP address, so the client can connect to the destination."),
("Computer Networks","HTTP","Easy","What is the difference between HTTP and HTTPS?","HTTPS is HTTP protected by TLS, which provides encryption and server authentication and can provide integrity protection."),
("Computer Networks","Subnetting","Hard","A network administrator needs to divide a network into smaller subnets. Explain the purpose of a subnet mask and one planning consideration.","A subnet mask identifies the network and host portions of an IP address. Plan subnet sizes for required hosts, network boundaries, routing and future growth."),
("Computer Networks","Congestion Control","Hard","Explain why TCP congestion control reduces its sending rate after congestion signals.","Reducing the sending rate helps prevent persistent overload and packet loss. TCP adjusts its congestion window based on signals such as loss or ECN to share network capacity more safely."),
("Computer Networks","Routing","Medium","What is the role of a router?","A router forwards packets between networks using destination IP addresses and routing information."),
("Computer Networks","Network Security","Hard","Why is multi-factor authentication stronger than password-only authentication?","It requires evidence from distinct factor categories, so a stolen password alone may not be sufficient to access an account."),
("Computer Networks","Transport Layer","Medium","Compare TCP and UDP.","TCP is connection-oriented and provides reliable ordered byte-stream delivery. UDP is connectionless and message-oriented with lower protocol overhead but no built-in delivery or ordering guarantee.")
]

def main():
    DATA.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(ROWS, columns=["subject","topic","difficulty","question","answer"])
    # Add one deliberate duplicate and one incomplete row to demonstrate cleaning.
    df = pd.concat([df, df.iloc[[0]], pd.DataFrame([{
        "subject":"Python","topic":"Loops","difficulty":"Easy","question":"   ","answer":""
    }])], ignore_index=True)
    df.to_csv(RAW, index=False)
    cleaned = df.copy()
    for col in ["subject","topic","difficulty","question","answer"]:
        cleaned[col] = cleaned[col].astype("string").str.strip()
    cleaned = cleaned.replace("", pd.NA).dropna(subset=["subject","topic","difficulty","question","answer"])
    cleaned["difficulty"] = cleaned["difficulty"].str.title()
    cleaned = cleaned[cleaned["difficulty"].isin(["Easy","Medium","Hard"])]
    cleaned = cleaned.drop_duplicates(subset=["question"], keep="first").reset_index(drop=True)
    cleaned.to_csv(CLEAN, index=False)
    print(f"Raw rows: {len(df)} | Clean rows: {len(cleaned)}")
    print(f"Saved: {RAW}\nSaved: {CLEAN}")

if __name__ == "__main__":
    main()
