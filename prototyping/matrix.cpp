#include <iostream>
#include <vector>
#include <cmath>

using namespace std;

typedef vector<double> vector1D;
typedef vector<vector<double>> vector2D;
// typedef vector3D = vector<vector<vector<double>>>;



//The sigmoid function
double sigmoid(double x){
  return 1/(1+exp(-x));
}

/*
This is the derivative of the sigmoid function
and in order to get the correct result the input
should be the sigmoid function itself
*/ 
double sigmoidD(double x){
  return x*(1-x);
}

// This is a function that multiplys 2 matrices and returns the result
vector2D matrixM2D(const vector2D& A, const vector2D& B){
  if(A.empty()||B.empty()||A[0].size()!=B.size()){
    cerr << "Error: Invalid 2D matrices.\n";
    return {{}};
  }

  size_t rowsA = A.size();
  size_t colA = A[0].size();
  size_t colB = B[0].size();

  vector2D c(rowsA, vector1D(colB, 0));

  //Needs Attention
  //The time complexity: O(n^3)
  for(int i = 0; i < rowsA; i++) {
    for(int j = 0; j < colB; j++) {
      for(int k = 0; k < colA; k++) {
        c[i][j] += A[i][k] * B[k][j];
      }
    }
  }

  return c;
}

//this gives the dot product of 2 1D vectors
double dot(const vector1D& A, const vector1D& B){
  if(A.empty()||B.empty()||A.size()!=B.size()){
    cerr << "Error: Invalid vectors for dot product.\n";
    return 0;
  }

  size_t colA = A.size();
  size_t colB = B.size();
  double sum = 0.0;

  for(int i=0;i<colA;i++){
    sum+=A[i]*B[i];
  }
  return sum;
}

vector2D transpose(const vector2D& M){
  if(M.empty()||M[0].empty()){
    cerr<<"Error: Cannot transpose this matrix!\n";
      return {{}};
  }
  size_t rows = M.size();
  size_t cols = M[0].size();

  vector2D T(cols,vector1D(rows,0.0));

  for(size_t i=0; i<rows;i++){
    for(size_t j=0;j<cols;j++){
      T[j][i] = M[i][j];
    }
  }
  return T;
}

vector2D neuralNet(const vector1D x,const vector1D y, vector2D& w){
  double L1 = dot(x, w[0]);

  return {{}};
}


//The main execution
int main(){
  vector2D a = {
                {1,2,3},
                {4,5,6},
                {7,8,9}
              };
  vector2D b = {
                {1,2,3},
                {4,5,6},
                {7,8,9}
              };
vector2D C = matrixM2D(a, b);

std::cout << "Resultant Matrix:\n";
  for (const auto& row : C) {
    for (int val : row) {
        std::cout << val << " ";
    }
    std::cout << "\n";
  }
}
