class Solution {
    // numbers = [2,7,11,15], target = 9
public:
    vector<int> twoSum(vector<int>& numbers, int target) {
        int n = numbers.size();
        int left = 0;
        int right = n - 1; // 4
        while (left < right) { // 0 < 3, 0 < 2, 0 < 1
            int curr = numbers[left] + numbers[right]; 
            if (curr < target) left++; 
            if (curr > target) right--; 
            if (curr == target) { 
                return {left + 1, right + 1};
            }
        }
        return {};
    }
};