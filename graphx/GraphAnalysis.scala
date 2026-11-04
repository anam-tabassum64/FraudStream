
import org.apache.spark.graphx._
import org.apache.spark.sql.functions._

val inputPath = "/home/anam/projects/FraudStreamFresh/data/processed/graphx_transactions"

val tx = spark.read.parquet(inputPath).cache()

// Create unique account vertices
val accounts = tx.select(col("source").as("account"))
  .union(tx.select(col("destination").as("account")))
  .distinct()
  .withColumn("id", monotonically_increasing_id())
  .cache()

// Map account names to vertex IDs
val sources = accounts.select(
  col("account").as("source"),
  col("id").as("srcId")
)

val destinations = accounts.select(
  col("account").as("destination"),
  col("id").as("dstId")
)

// Build GraphX vertices
val vertices = accounts.select("id", "account").rdd.map { row =>
  (row.getAs[Long]("id"), row.getAs[String]("account"))
}

// Build directed transaction edges
val edges = tx
  .join(sources, Seq("source"))
  .join(destinations, Seq("destination"))
  .select("srcId", "dstId", "amount", "is_fraud")
  .rdd.map { row =>
    Edge(
      row.getAs[Long]("srcId"),
      row.getAs[Long]("dstId"),
      (row.getAs[Double]("amount"), row.getAs[Int]("is_fraud"))
    )
  }

// Construct the GraphX graph
val fraudGraph = Graph(vertices, edges).cache()

println("GRAPHX NETWORK ANALYSIS")
println("-----------------------")
println(s"Vertices (accounts): ${fraudGraph.numVertices}")
println(s"Edges (transactions): ${fraudGraph.numEdges}")
println(s"Fraud edges: ${fraudGraph.edges.filter(_.attr._2 == 1).count()}")

// Accounts involved in fraudulent transactions
val suspiciousAccounts = fraudGraph.triplets
  .filter(_.attr._2 == 1)
  .flatMap(t => Seq(t.srcId, t.dstId))
  .distinct()

println(s"Accounts involved in fraud: ${suspiciousAccounts.count()}")

// Highest transaction activity
println("Top 10 accounts by outgoing transactions:")
fraudGraph.outDegrees
  .join(fraudGraph.vertices)
  .map { case (_, (degree, account)) => (account, degree) }
  .takeOrdered(10)(Ordering.by[(String, Int), Int](-_._2))
  .foreach(println)


// PageRank centrality
println("\nTOP 10 ACCOUNTS BY PAGERANK")

val ranks = fraudGraph.pageRank(3).vertices

ranks.join(fraudGraph.vertices)
  .map { case (_, (rank, account)) => (account, rank) }
  .takeOrdered(10)(
    Ordering.by[(String, Double), Double](-_._2)
  )
  .foreach(println)

println("PageRank analysis completed.")

println("GraphX analysis completed.")
