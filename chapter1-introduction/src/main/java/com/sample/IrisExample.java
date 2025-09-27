package com.sample;

import smile.classification.DecisionTree;
import smile.data.Tuple;
import smile.data.formula.Formula;
import smile.io.Read;

import java.util.Arrays;

public class IrisExample {

    public static void main(String[] args) {

        try {
            var iris = Read.arff("D:\\Java Projects\\city-springboot\\ai-ml-learning-java\\chapter1-introduction\\src\\main\\resources\\iris.arff");
            // Print dataset info
            System.out.println(iris.toString());

            // Get distinct classes/labels{"Iris-setosa", "Iris-versicolor", "Iris-virginica"};
            var labels = Arrays.stream(iris.column("class").toStringArray()).distinct().toArray();

            //train decision tree, with left hand side values of class
            DecisionTree tree = DecisionTree.fit(Formula.lhs("class"), iris);
            System.out.println(tree);

//            // Test prediction on first row
            int prediction = tree.predict(iris.drop("class").get(0));
            System.out.println("Predicted: " + labels[prediction]);

            // Create a manual tuple basically an input data to analyse on
            var manualTuple = Tuple.of(iris.schema(), new double[]{5.1, 3.5, 2.5, 1.76}) ;
            System.out.println(labels[tree.predict(manualTuple)]);

        } catch (Exception exception) {
            System.out.println("Exception occurred " + exception);
        }
    }
}
