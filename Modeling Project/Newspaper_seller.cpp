#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <ctime>
using namespace std;
int main() {
// Prices
double P, C, S;
cout << "Enter selling price: ";
cin >> P;
cout << "Enter paper cost: ";
cin >> C;
cout << "Enter scrap price: ";
cin >> S;
// Purchase quantities
int X[7] = { 40, 50, 60, 70, 80, 90, 100 };
// Total profits for each quantity
double total[7] = { 0, 0, 0, 0, 0, 0, 0 };
int days, choice;
cout << "\nEnter number of days: ";
cin >> days;
cout << "\n1. Manual Simulation";
cout << "\n2. Random Simulation";
cout << "\nChoose: ";
cin >> choice;
// Cumulative probabilities
double good[7] = { 0.03, 0.08, 0.23, 0.43, 0.78, 0.93, 1.00 };
double fair[7] = { 0.10, 0.28, 0.68, 0.88, 0.96, 1.00, 1.00 };
double poor[7] = { 0.44, 0.66, 0.82, 0.94, 1.00, 1.00, 1.00 };
int demandValues[7] = { 40, 50, 60, 70, 80, 90, 100 };
int d[1000];
srand(time(0));
// Input or generate demand
for (int day = 0; day < days; day++) {
if (choice == 1) {
cout << "Enter demand for Day " << day + 1 << ": ";
cin >> d[day];
}
else {
double r1 = (double)rand() / RAND_MAX;
double r2 = (double)rand() / RAND_MAX;
double* cdf;
if (r1 < 0.35)
cdf = good;
else if (r1 < 0.80)
cdf = fair;
else
cdf = poor;
d[day] = 100;
for (int i = 0; i < 7; i++) {
if (r2 < cdf[i]) {
d[day] = demandValues[i];
break;
}
}
}
}
// Calculate profit
cout << fixed << setprecision(2);
cout << "\n========== Daily Profit ==========\n";
for (int day = 0; day < days; day++) {
cout << "\nDay " << day + 1;
cout << " | Demand = " << d[day] << endl;
for (int i = 0; i < 7; i++) {
double revenue, cost, lostProfit = 0, scrapSales = 0;
// Revenue
if (X[i] > d[day])
revenue = P * d[day];
else
revenue = P * X[i];
// Cost
cost = X[i] * C;
// Lost profit
if (X[i] <= d[day])
lostProfit = (d[day] - X[i]) * (P - C);
// Scrap sales
if (X[i] > d[day])
scrapSales = (X[i] - d[day]) * S;
// Profit
double Z = revenue - cost - lostProfit + scrapSales;
total[i] += Z;
cout << "Buy " << X[i] << " = " << Z << " $ | ";
}
cout << endl;
}
// Display total profit
cout << "\n========== Total Profit ==========\n";
for (int i = 0; i < 7; i++) {
cout << "X = " << X[i]
<< " | Total = " << total[i] << " $\n";
}
// Find maximum profit
int best = 0;
for (int i = 1; i < 7; i++) {
if (total[i] > total[best])
best = i;
}
// Final answer
cout << "\nBest quantity = " << X[best];
cout << "\nMaximum profit = " << total[best] << " $\n";
return 0;
}