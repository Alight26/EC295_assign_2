clear
set more off
cap log close

cd "INSERT THE PATH TO THE FOLDER WHERE YOU STORE THE DATA"

capture log close
log using "INSERT YOUR LAST NAME AND STUDENT NUMBER HERE.log", replace

*************************************
************ Q1 & Q2 ****************
*************************************

use "EC295Assignment2.dta", clear
set seed INSERT YOUR STUDENT NUMBER HERE
sample 95

*Insert your stata commands  (for questions 1 and 2) below here












*Insert your stata commands (for questions 1 and 2) above this  line

*************************************
******* Question 3 ******************
*************************************

use EC295_Stock_Returns_1931_2001,clear

*Insert your stata commands for question 3 below here














	
*Insert your stata commands for question 3 above this  line


log close
