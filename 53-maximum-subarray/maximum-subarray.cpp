class Solution {
    // nums = [-2,1,-3,4,-1,2,1,-5,4]
public:
    int maxSubArray(vector<int>& nums) {
        int curr = nums[0]; // -2
        int best = nums[0]; // -2

        for (int i = 1; i < nums.size(); i++) {
            // max(1, -2 + 1) = 1
            // max(-3, 1 + -3) = -2
            // max(4, -2 + 4) = 4
            // max(-1, 4 + -1) = 3
            // max(2, 3 + 2) = 5
            // max(1, 5 + 1) = 6
            // max(-5, 6 + -5) = 1
            // max(4, 1 + 4) = 5
            curr = max(nums[i], curr + nums[i]); 
            // max(-2, 1) = 1
            // max(1, -2) = 1
            // max(1, 4) = 4
            // max(4, 3) = 4
            // max(4, 5) = 5
            // max(5, 6) = 6
            // max(6, 1) = 6
            // max(6, 5) = 6
            best = max(best, curr);
        }
        return best; // 6
    }
};