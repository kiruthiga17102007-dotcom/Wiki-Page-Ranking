import java.io.*;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.*;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class WikiPageRank {

    private static final double DAMPING = 0.85;
    private static final int ITERATIONS = 10;

    // Reads the directed edges and builds the graph.
    public static class GraphMapper
            extends Mapper<LongWritable, Text, Text, Text> {

        private final Text outputKey = new Text();
        private final Text outputValue = new Text();

        public void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString().trim();

            if (line.isEmpty() || line.startsWith("#")) {
                return;
            }

            String[] parts = line.split("\\s+");

            if (parts.length < 2) {
                return;
            }

            String source = parts[0];
            String destination = parts[1];

            outputKey.set(source);
            outputValue.set("L:" + destination);
            context.write(outputKey, outputValue);

            outputKey.set(destination);
            outputValue.set("N");
            context.write(outputKey, outputValue);
        }
    }

    public static class GraphReducer
            extends Reducer<Text, Text, Text, Text> {

        public void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            TreeSet<String> links = new TreeSet<>();

            for (Text value : values) {
                String item = value.toString();

                if (item.startsWith("L:")) {
                    links.add(item.substring(2));
                }
            }

            context.write(key, new Text(String.join(",", links)));
        }
    }
    // Initializes every node with an equal PageRank score.
    public static class InitMapper
            extends Mapper<LongWritable, Text, Text, Text> {

        public void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString();
            int tab = line.indexOf('\t');

            if (tab < 0) {
                return;
            }

            String node = line.substring(0, tab);
            String adjacency = line.substring(tab + 1);

            double initialRank =
                    1.0 / context.getConfiguration().getInt("pagerank.nodes", 1);

            context.write(
                    new Text(node),
                    new Text(initialRank + "|" + adjacency)
            );
        }
    }

    // Calculates the total rank of nodes with no outgoing links.
    public static class DanglingMapper
            extends Mapper<LongWritable, Text, Text, DoubleWritable> {

        public void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString();
            int tab = line.indexOf('\t');

            if (tab < 0) {
                return;
            }

            String state = line.substring(tab + 1);
            int separator = state.indexOf('|');

            if (separator < 0) {
                return;
            }

            double rank = Double.parseDouble(state.substring(0, separator));
            String adjacency = state.substring(separator + 1);

            if (adjacency.isEmpty()) {
                context.write(new Text("D"), new DoubleWritable(rank));
            }
        }
    }

    public static class DanglingReducer
            extends Reducer<Text, DoubleWritable, Text, DoubleWritable> {

        public void reduce(Text key, Iterable<DoubleWritable> values,
                           Context context)
                throws IOException, InterruptedException {

            double total = 0.0;

            for (DoubleWritable value : values) {
                total += value.get();
            }

            context.write(key, new DoubleWritable(total));
        }
    }
    // Sends rank contributions to neighboring nodes.
    public static class RankMapper
            extends Mapper<LongWritable, Text, Text, Text> {

        public void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString();
            int tab = line.indexOf('\t');

            if (tab < 0) {
                return;
            }

            String node = line.substring(0, tab);
            String state = line.substring(tab + 1);

            int separator = state.indexOf('|');

            if (separator < 0) {
                return;
            }

            double rank = Double.parseDouble(state.substring(0, separator));
            String adjacency = state.substring(separator + 1);

            // Preserve the node and its outgoing links.
            context.write(new Text(node), new Text("S:" + adjacency));

            if (!adjacency.isEmpty()) {
                String[] neighbors = adjacency.split(",");
                double contribution = rank / neighbors.length;

                for (String neighbor : neighbors) {
                    context.write(
                            new Text(neighbor),
                            new Text("C:" + contribution)
                    );
                }
            }
        }
    }

    // Calculates the updated PageRank of each node.
    public static class RankReducer
            extends Reducer<Text, Text, Text, Text> {

        public void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            double incomingRank = 0.0;
            String adjacency = "";

            for (Text value : values) {
                String item = value.toString();

                if (item.startsWith("C:")) {
                    incomingRank +=
                            Double.parseDouble(item.substring(2));
                } else if (item.startsWith("S:")) {
                    adjacency = item.substring(2);
                }
            }

            Configuration conf = context.getConfiguration();

            int nodes = conf.getInt("pagerank.nodes", 1);
            double danglingShare =
                    conf.getDouble("pagerank.dangling.share", 0.0);

            double newRank =
                    (1.0 - DAMPING) / nodes
                    + DAMPING * (incomingRank + danglingShare);

            context.write(
                    key,
                    new Text(newRank + "|" + adjacency)
            );
        }
    }
    // Counts the number of nodes in the generated graph.
    private static int countNodes(FileSystem fs, Path graphPath)
            throws IOException {

        Path partFile = new Path(graphPath, "part-r-00000");
        int count = 0;

        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(fs.open(partFile)))) {

            while (reader.readLine() != null) {
                count++;
            }
        }

        return count;
    }

    // Reads the total dangling-node rank from the Hadoop output.
    private static double readDanglingRank(FileSystem fs, Path path)
            throws IOException {

        Path partFile = new Path(path, "part-r-00000");

        if (!fs.exists(partFile)) {
            return 0.0;
        }

        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(fs.open(partFile)))) {

            String line = reader.readLine();

            if (line == null) {
                return 0.0;
            }

            int tab = line.indexOf('\t');

            if (tab < 0) {
                return 0.0;
            }

            return Double.parseDouble(line.substring(tab + 1));
        }
    }

    public static void main(String[] args) throws Exception {

        if (args.length != 2) {
            System.err.println(
                    "Usage: WikiPageRank <input path> <output path>"
            );
            System.exit(1);
        }

        Configuration conf = new Configuration();

        Path inputPath = new Path(args[0]);
        Path outputPath = new Path(args[1]);

        FileSystem fs = outputPath.getFileSystem(conf);

        // Remove previous output if it exists.
        if (fs.exists(outputPath)) {
            fs.delete(outputPath, true);
        }

        // JOB 1: Build the directed graph.
        Path graphPath = new Path(outputPath, "graph");

        Job graphJob = Job.getInstance(conf, "PageRank - Build Graph");
        graphJob.setJarByClass(WikiPageRank.class);

        graphJob.setMapperClass(GraphMapper.class);
        graphJob.setReducerClass(GraphReducer.class);

        graphJob.setOutputKeyClass(Text.class);
        graphJob.setOutputValueClass(Text.class);
        graphJob.setNumReduceTasks(1);

        FileInputFormat.addInputPath(graphJob, inputPath);
        FileOutputFormat.setOutputPath(graphJob, graphPath);

        if (!graphJob.waitForCompletion(true)) {
            throw new RuntimeException("Graph construction failed.");
        }

        // Count all unique nodes.
        int nodes = countNodes(fs, graphPath);

        if (nodes == 0) {
            throw new RuntimeException("No nodes found in the input.");
        }

        System.out.println("Total nodes: " + nodes);

        // JOB 2: Initialize PageRank values.
        Configuration initConf = new Configuration(conf);
        initConf.setInt("pagerank.nodes", nodes);

        Job initJob = Job.getInstance(
                initConf, "PageRank - Initialize"
        );

        initJob.setJarByClass(WikiPageRank.class);
        initJob.setMapperClass(InitMapper.class);
        initJob.setNumReduceTasks(0);

        initJob.setOutputKeyClass(Text.class);
        initJob.setOutputValueClass(Text.class);

        Path currentPath = new Path(outputPath, "initial");

        FileInputFormat.addInputPath(initJob, graphPath);
        FileOutputFormat.setOutputPath(initJob, currentPath);

        if (!initJob.waitForCompletion(true)) {
            throw new RuntimeException("PageRank initialization failed.");
        }

        // JOBS 3 onwards: Run PageRank iterations.
        for (int iteration = 1; iteration <= ITERATIONS; iteration++) {

            System.out.println(
                    "Starting PageRank iteration " + iteration
            );

            // Calculate dangling-node rank.
            Path danglingPath = new Path(
                    outputPath, "dangling-" + iteration
            );

            Job danglingJob = Job.getInstance(
                    conf, "PageRank - Dangling Nodes " + iteration
            );

            danglingJob.setJarByClass(WikiPageRank.class);
            danglingJob.setMapperClass(DanglingMapper.class);
            danglingJob.setReducerClass(DanglingReducer.class);

            danglingJob.setOutputKeyClass(Text.class);
            danglingJob.setOutputValueClass(DoubleWritable.class);
            danglingJob.setNumReduceTasks(1);

            FileInputFormat.addInputPath(danglingJob, currentPath);
            FileOutputFormat.setOutputPath(danglingJob, danglingPath);

            if (!danglingJob.waitForCompletion(true)) {
                throw new RuntimeException(
                        "Dangling-node calculation failed."
                );
            }

            double danglingRank =
                    readDanglingRank(fs, danglingPath);

            double danglingShare = danglingRank / nodes;

            // Calculate the updated PageRank values.
            Configuration rankConf = new Configuration(conf);
            rankConf.setInt("pagerank.nodes", nodes);
            rankConf.setDouble(
                    "pagerank.dangling.share", danglingShare
            );

            Path nextPath = new Path(
                    outputPath, "iteration-" + iteration
            );

            Job rankJob = Job.getInstance(
                    rankConf, "PageRank - Iteration " + iteration
            );

            rankJob.setJarByClass(WikiPageRank.class);
            rankJob.setMapperClass(RankMapper.class);
            rankJob.setReducerClass(RankReducer.class);

            rankJob.setOutputKeyClass(Text.class);
            rankJob.setOutputValueClass(Text.class);
            rankJob.setNumReduceTasks(1);

            FileInputFormat.addInputPath(rankJob, currentPath);
            FileOutputFormat.setOutputPath(rankJob, nextPath);

            if (!rankJob.waitForCompletion(true)) {
                throw new RuntimeException(
                        "PageRank iteration " + iteration + " failed."
                );
            }

            currentPath = nextPath;

            System.out.println(
                    "Completed PageRank iteration " + iteration
            );
        }

        System.out.println("PageRank processing completed!");
        System.out.println("Final results: " + currentPath);
    }
}
