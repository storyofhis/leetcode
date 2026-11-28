class Solution {
public:
    int maxArea(vector<int>& height) {
        int n = height.size();
        int left = 0, right = n - 1;
        int ans = 0;
        while (left <= right) {
            int currArea = right - left; // 8, 7, 6
            if (height[left] < height[right]) { // 1 < 7, 
                currArea = currArea * height[left]; // 8 * 1, 
                left++;
            } else {
                currArea = currArea * height[right]; // 7 * 7
                right--;
            }
            ans = max(ans, currArea);
        }

        return ans;
    }
};