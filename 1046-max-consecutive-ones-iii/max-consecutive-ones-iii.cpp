class Solution {
    // nums = [1,1,1,0,0,0,1,1,1,1,0], k = 2
public:
    int longestOnes(vector<int>& nums, int k) {
        int left = 0;
        int right = 0;
        int ans = 0;

        int numZeroes = 0;
        for (right = 0; right < nums.size(); right++) {
            if (nums[right] == 0) numZeroes++; // numZeroes: 0 0 0 1 2 3 3 3

            if (numZeroes > k) {  // 3 > 2, 3 > 2, 3 > 2
                if (nums[left] == 0) numZeroes--; // 2
                left++; // 1 2 3
            }

            if (numZeroes <= k) {
                ans = max(ans, right - left + 1); // 7 - 3 + 1 = 5
            }
        }

        return ans;
    }
};