### Basic of this system
1. Candidate - An Item that might be a good recommendation
2. Candidate Generation- Narrow down the candidates from the bulk - things like popular items, repurchases, frequently ordered together, co-purchases, embedding neighbours
3. Ranking - carefully ordering the ranks. In this case the top 12
4. Feature - a measurable fact that the model learns from
5. Label - The answer you are training your model to predict
6. Embedding - A list of numbers representing a customer or an item learned so that similar things end up close together. Its a vector. 

### Why use DuckDB?
1. To process large files. The size of the csv is over 3GB. If we load it directly, it will consume similar amout of space in RAM which is not ideal. 
2. DuckDB is a database that runs inside a python process without needing any server to install or configure. 
3. This processes data in chunks. Runs in parallel across CPU. 
4. Lets you use SQL
5. Lets you use parquet directly. 

### What is Parquet?
A format for data table. Column by Column as a binary
Stored in files and much smaller in size. 
Speed- Only reads the column it needs

### Why use UV?
Much faster. Written in RUST. Manages venv on its own. s